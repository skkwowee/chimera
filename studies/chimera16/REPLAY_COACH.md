# Chimera replay desk · December 20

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

**Correction to the original pace results below.** [Eight missing sample times](development/poseprior.csv) had no team rows in demo parser output. For players alive at cutoff, poseprior16.py rebuilt 67 missing positions across two seconds from the immediately preceding tick in a separate cache. The original one-second analysis included 20 affected training slots. Their artificial speed spikes distorted scaling. [The corrected refit](development/paceprior.csv) still improved surge and brake forecasts in all 16 series on both splits. The extra braking gain from own footsteps fell from 0.000124 to 0.000066 on teams and from 0.000107 to 0.000071 on maps. Both corrected intervals include zero. Use paceprior16.py after poseprior16.py. Original downstream results below retain their original caches. See the corrected alert and round results at the end of this report.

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

### Before contact, which paths expose a hidden player?

[One-second firearm injury forecasts](development/pressurearc.csv) start from 48,153 preplant player observations with no estimated enemy sight of the player at cutoff. Prior contact is possible. Of these, 3,213 had an open incoming torso ray on at least one static path combination at 0.5 or 1 second. They contained 382 of 488 injuries, including ties. We refit the long-path baseline on this subset. For each enemy, weight the open fraction of four movement options by current aim alignment and distance, zeroing it for estimated smoke on the current line or an attacker flash. We compare peak threat, sums across enemies, paired threats sharing a target path and horizontal angle between those threats. These are spectator features. Paths assume fixed map geometry and do not predict future utility.

The pooled model improved Brier over the path baseline by 0.00344 across teams and 0.00273 across maps. Only the team series interval excluded zero. On held maps the weighted average forecast was 12.1% versus 13.0% observed. At 20% it flagged 583 cases with 215 hits, 368 false alarms and median lead 0.45 seconds on hits. Only 167 observations allowed two unblocked threats on a common path. Adding separation barely changed predictions against either pooled scores or cyclically reassigned bearings. This does not establish a crossfire advantage.

Summing threats across enemies and summarizing across paths improved over peak alone by 0.00105 and 0.00100. Explicit pair products added zero and −0.00006. A single enemy covering many paths can also raise these sums. Replay wording for a flagged case could be “Several routes out of cover could open a sightline here.” Check the number of routes first. Run pressurearc16.py after delayrisk16.py and delayreply16.py.

### How much warning does projected exposure give?

[One spectator alert per round](development/pressurecalls.csv) uses the first crossing, highest score then lowest slot. Among 518 parent rounds, 474 had an eligible observation and 241 had an eligible injury. At 20% on held maps, summed pressure caught 115 injuries with 182 false alarms versus 103 and 184 for paths alone. At 50%, summed pressure gave 46 correct calls and 31 false alarms. Mean prediction and precision both rounded to 59.7%, but ten-bin calibration error was 10 percentage points. Median lead on correct calls was 0.40 seconds and just 16 gave half a second or more. This is too late and noisy for live advice.

[Separating one attacker from the others](development/pressurebreadth.csv), we picked the enemy with the largest projected threat and averaged their score across four target movements at two horizons. This improved Brier over peak alone by 0.00048 across teams and 0.00042 across maps. Both intervals include zero. Adding the average of the remaining enemies separately yielded zero and −0.000008. Only 182 observations had multiple enemies with positive scores. Reassigning threat weights across enemies was competitive. We cannot attribute the improvement to coordination. Run pressurebreadth16.py and pressurecalls16.py after pressurearc16.py.

### Can the map alone warn a player?

[All 97,265 scored living slots](development/maprisk.csv) include lone survivors and 1,757 one-second firearm injuries. Neither eligibility nor predictors require enemy positions. The baseline uses own movement, equipment, damage, firing, clock, phase and approximate teammate layout. For each nearest navigation node, sample 64 hypothetical standing viewpoints within 1,500 units, allowing repeats in sparse areas. Exclude points within 100 units of the current torso. Count static open rays, rear rays and occupied bearing sectors now and after extending or reversing the last half-second of horizontal displacement up to 125 units. Blocked torso movement stays still. This ignores actual occupancy, utility and full movement physics.

Forward projection worsened Brier slightly on held maps (0.000007). **Reversing movement beat projecting forward** by 0.000040 across teams and 0.000050 across maps, with both series intervals excluding zero. Reversal approximates where a player just was. It may detect a recent peek or movement constraints. It does not recommend backing up. The forward model at 20% gave 961 held-map warnings with 591 false alarms and 0.17 seconds median lead on hits. Compare actual past exposure next. Run mapopen16.py with embreex and maprisk16.py after generating pose, weapon and damage caches.

### Did the player just step out of cover?

[Recorded torso movement](development/mappeek.csv) changes which hypothetical viewpoints have an open ray. Keep sampled eyes, distance exclusions and bearing sectors fixed at the cutoff and use recorded crouch and elevation at 0, 0.5 and 1 second ago. The control includes current exposure, horizontal and vertical displacement, blocked movement flags, own firing and damage, equipment and teammate spacing. No enemy positions enter this injury test.

Newly opened rays in the last half second improved one-second injury Brier by 0.000032 on teams and 0.000037 on maps. Closed rays alone gave 0.000004 and 0.000011. Using both changes beat changes in the preceding half second by 0.000062 across teams and 0.000064 across maps. Both timing intervals exclude zero. Actual changes did not clearly beat a flat backward projection. Across 92,460 quiet observations without own shots or HP loss in the last second, the gain over motion was just 0.000012 and 0.000013. These are exploratory series intervals.

[First alert per player per round](development/mapcalls.csv) at 20% on held maps caught 340 injuries with 551 false alarms versus 341 and 543 for motion. Median lead was 0.17 seconds. Mean predicted risk was 43.1% versus 38.2% observed. Only seven alerts were quiet. Restricting eligibility to quiet moments and lowering the threshold to 10% caught 29 of 945 positive player-rounds with 188 false alarms. Use this for replay review only. A suitable prompt when the ray count rises is “You opened up another angle here. Which line were you holding?” It cannot establish an enemy was there.

[Round outcome refits](development/peekwin.csv) use spectator context across both teams and change only the 10,704 preplant forecasts. Adding new exposure totals worsened full Brier by 0.000135 across teams and improved it by 0.000150 across maps. Pairing the exposure with the same player's shots, steps, damage, movement and health failed to beat a rotated teammate consistently. No round model change.

After mapopen16.py and maprisk16.py run mappast16.py with embreex, then mappeek16.py and mapcalls16.py. Run peekwin16.py with the eventowner16.py prerequisites.

### Quiet approaches and stopping timing

[Missing pose audit](development/poseholes.csv) found 35 live windows with an intermediate 8 Hz sample stored as zeros, including 15 scored windows. That produced apparent speeds above 22,000 units per second. We now zero the affected one-second movement summaries in maprisk16 and its descendants and mask incomplete half seconds in peekstop16. The preceding map injury results have been refit. Earlier independent uses of fine poses still need review. In quiet-only fits, masking alone improved Brier by 0.000120 across teams and 0.000111 across maps. After correction, separate quiet training gained only 0.000006 and 0.000004 over pooled fits.

[Quiet approaches](development/quietpeek.csv) require no own shots or health loss in the last second. Adding half-second changes in speed, lateral movement and aim steadiness improved one-second injury Brier by 0.000023 across teams and 0.000026 across maps. Both series intervals exclude zero against the baseline and against the same features shifted half a second earlier. Additional alignment to hypothetical open map positions failed to improve on stopping features or a teammate orientation control. These are movement measurements. They cannot establish intent or which keys were pressed.

[First warning at 10%](development/quietcalls.csv) on held maps caught 42 of 945 positive player-rounds with 315 false alarms versus 39 with 228 false alarms for the baseline. Mean predicted risk was 13.5% versus 11.8% observed. Median lead was 0.45 seconds. The delayed subset in quietpeek excludes 191 early events after scoring and serves only as a diagnostic.

[A direct timing test](development/quietlead.csv) instead keeps every row and counts first injuries on ticks 17–64 as positives. Stopping features improved Brier by 0.000008 and 0.000011 over the same target without them. Only the map interval excluded zero. [Held-map calls](development/quietleadcalls.csv) at 10% gave 16 timely hits with 128 misses including five early injuries. This remains a replay diagnostic.

Run poseholes16.py, maprisk16.py, mappeek16.py and mapcalls16.py with the existing development caches. Then run peekaim16.py with embreex, quietpeek16.py, quietcalls16.py and quietlead16.py.

### Does stopping predict who hits first?

[Quiet player forecasts](development/quietrace.csv) separate approaching action from the result. Action means the player fires, deals firearm damage or takes firearm damage in the next second. Of 92,460 observations, 3,029 had action. The player dealt damage first in 906 and took it first in 804. Equal ticks and shots without damage count toward neither side. Opponents can differ between hits.

Adding the latest half second of stopping and aim changes improved action Brier by 0.000283 on both splits, with improvements in all 16 series. It beat the same features half a second earlier by 0.000208 and 0.000217. Within action windows, the direction of the first hit remained uncertain. Multiplying action probability by conditional first-hit probability gave only a 0.000009 improvement over directly forecasting outgoing damage first on held maps and worsened incoming-first Brier by 0.000003. The conditional fit uses training events only. The product is evaluated across all quiet windows.

[First alerts per player-round](development/quietracecalls.csv) at 20% on held maps produced 142 correct calls and 483 false alarms versus 127 and 351 for the baseline. Median lead on hits was 0.41 seconds. [Preplant round refits](development/peekstopwin.csv) also showed no consistent gain from team stopping totals or matching movement to the same player's newly opened angles and shots. Run quietrace16.py after quietpeek16.py, nextfire16.py and gunlabels16.py. Run peekstopwin16.py with the peekwin16.py inputs.

### Corrected alerts and round forecasts after recovering missing poses

These results supersede the original pace and danger numbers above. Run pacerefit16.py and dangerrefit16.py after paceprior16.py. Each writes separate outputs and checks the nested predictions against the repaired pace cache.

* [Surge alerts](development/pacealertprior.csv) at 0.40 on held maps fired in 447 of 518 rounds. There were 273 hits, 161 false alarms and 13 unobserved outcomes. Mean score was 49.9% against 62.9% observed. [At matched times](development/pacecastprior.csv), the finer player choice alone was right 22 times versus eight for the coarse choice alone. [Only 28](development/pacecastdangerprior.csv) of the 447 players dealt or took firearm damage within two seconds.
* [Projected paths](development/pacedangerprior.csv) improved one-second hidden injury Brier from 0.010434 to 0.009682 on held maps. [At 0.30](development/dangercastprior.csv), 79 of 161 warnings were correct versus 71 baseline hits at those moments. Median lead on hits was 0.31 seconds.
* [Nested movement forecasts](development/pacebridgeprior.csv) worsened round Brier versus the direct model by 0.000189 across teams and 0.000197 across maps. Both intervals include zero. No benchmark change.

### Does a nearby teammate signal an imminent fight?

[Quiet player refits](development/materace.csv) add living teammates who fired or slowed in the latest and preceding half seconds. We count those teammates, then weight their actions by distance. No enemy locations enter this test. Teammate information comes from the replay and may exceed what the player knew. The target within one second is an own firearm discharge or firearm damage dealt or received.

Distance-weighted context improved Brier over the player baseline by 0.000275 across teams and 0.000281 across maps. The smaller differences versus team counts and rotating actions among living teammates were uncertain. Predicting who inflicted damage first across all quiet windows did not consistently improve.

[First alerts](development/materacecalls.csv) at 20% on held maps produced 224 hits and 604 false alarms, versus 142 and 483 without teammate actions. Median lead on hits was 0.39 seconds. The mean score was 29.0% against 27.1% observed.

[At equal review volume](development/matebudget.csv), the top 500 held-map player windows contained 162 hits with nearby actions, 151 with team counts, 151 with rotated histories and 135 without teammate actions. On held teams the counts were 165, 158, 156 and 133. This ranking selects across the full development replay set and can repeat players or rounds. Intervals compare weighted hit counts per eligible observation with rankings fixed. These are offline clip suggestions. Run quietmate16.py, materace16.py and matebudget16.py after quietrace16.py.

### Rechecking delayed injury alerts

These repaired results supersede the original delayed injury numbers. After poseprior16.py run delayrefit16.py three times with arguments risk, inner and bridge in order. Then run delaycheck16.py and delayreports16.py. Separate inner and outer files carry the same fingerprint of the long model inputs. [Independent comparison](development/delaycheck.csv) found changes only to mean and variability of speed in 20 training slots on Dust2. All 11,563 held-out Dust2 predictions stayed identical. Elsewhere the refit changed which alerts crossed the threshold.

[Delayed injury Brier](development/delayriskprior.csv) improved over motion by 0.000823 across teams and 0.000963 across maps with the long projected paths. [First alerts](development/delayalertprior.csv) at 20% covered 394 of 518 held-map rounds. Of these, 108 had a first firearm injury from 0.5 through 2 seconds, 38 were too early and 248 had no hit. Median lead on timely hits was 1.10 seconds. Mean forecast was 34.2% against 27.4% observed. [At the same moments](development/delaycastprior.csv), the short model found 100 timely hits and motion alone found 85.

[Refitting round outcomes](development/delaybridgeprior.csv) with nested injury forecasts worsened Brier by 0.000243 on teams and 0.000398 on maps versus direct features. [Fixed adjustments](development/delayresidprior.csv) and [unanswered damage](development/delayanswerprior.csv) are separate diagnostics. The winner benchmark stays unchanged.

### Are two teammates looking toward the same place?

[Converging aim](development/focusrace.csv) uses the minimum distance between two 3D aim segments from 100 to 2,000 units ahead. In 7,242 quiet player windows a living teammate had fired in the last half second. The model combines segment separation, relative orientation and proximity. It uses replay teammate aim, ignores walls and smoke, and cannot establish a shared target or communication.

The quiet player fired, dealt firearm damage or took firearm damage within one second in 479 windows. Adding convergence improved action Brier by 0.001446 across teams and 0.001423 across maps over teammate position, recent activity and focal facing. It beat rotating ally orientations and using parallelism alone on both splits. Using the firing player's orientation from half a second earlier was competitive. Across 246 windows with a clear first damage direction, we could not establish who would hit first more accurately.

[First spectator calls per player-round](development/focusracecalls.csv) at 20% on held maps caught 155 actions with 321 false alarms versus 123 and 286 for the position baseline. Mean score was 30.8% against 32.6% observed. Median lead was 0.44 seconds. A replay prompt could read “Their aim lines are coming together. Watch whether the second player joins the fight.” Use only when the lines actually converge. Run quietfocus16.py and focusrace16.py after quietrace16.py.

### Does a wall separate the two aim lines?

For each living teammate who fired in the last half second, sample points every 50 units from 100 to 2,000 along their current aim. Retain points 100 to 2,000 units from the quiet player. Measure angular error from the quiet player's current view, then test rays from both eye positions to each point against the map. A stricter version excludes estimated smoke intersections and remaining flash effects on either player. This spectator test does not need enemy positions. It does assume access to exact ally orientation.

[Of 2,338 observations](development/focusgroups.csv) with at least one point within 10 degrees, 1,497 had no such point with both rays open. In the next second the quiet player fired, dealt or took firearm damage in 132 of those 1,497 cases (8.8%), compared with 177 of 841 with open rays (21.0%). The latter include 57 of 287 with only smoke or flash affected openings. Only 22 of 173 outgoing damage windows matched an opponent recently damaged by a firing teammate. Prior contact includes all damage types. In 113 unmatched cases there was no prior recorded target to compare.

[Adding wall checks](development/focusspace.csv) to unrestricted samples and convergence improved action Brier by 0.000363 across teams and 0.000399 across maps. Additional smoke and flash filtering lost 0.000013 on both splits. Orientation immediately before the teammate's last shot was competitive with current orientation when keeping positions fixed. There is no clear evidence the shot triggered a change. The improvement for matching a prior target was uncertain. [First held-map alerts](development/focusspacecalls.csv) at 20% gave 161 hits and 333 false alarms, with 0.42 seconds median lead. Only 13 calls involved damage to a matching opponent.

[Round winner refits](development/focuswin.csv) initially improved by 0.000169 and 0.000173 over stopping context and eligible counts. A control using only the fraction of sampled points in range of the quiet player captured nearly all that improvement. That control retains the teammate's firing direction but omits the quiet player's aim. Adding wall features or three-fold nested action probabilities showed no consistent benefit. Retain the benchmark.

Run focuswall16.py with embreex after focusrace16.py and poseprior16.py, then focustime16.py, focusvictim16.py, focusspace16.py and focuswin16.py.

### How spread out is the team when someone fires?

[Round refits](development/formwin.csv) cover 1,888 preplant windows with a quiet player and a living teammate who fired in the last half second. Sample the teammate's current aim line every 50 units, starting at 100. For each quiet player, take the best fraction of samples between 100 and the chosen maximum distance from that player. Aggregate by side with sums and maxima. This ignores walls and does not measure whether a teammate could actually help.

With a 2,000-unit maximum, adding these fractions to stopping context and eligible counts improved full-development winner Brier by 0.000152 across teams and 0.000159 across maps. Averaging over uniformly random directions at the same distances captured most of that gain (0.000110 and 0.000124). The difference between actual and averaged directions was uncertain. A separate continuous facing model failed to beat earlier or reassigned orientations consistently. Broad team spacing and motion summaries also did poorly.

[Adding half the difference](development/formtransfer.csv) between the two refits to the retained winner forecast only in eligible windows moved Brier from 0.150678 to 0.150587 across teams and 0.152406 to 0.152319 across maps. Both improved in 15 of 16 series. Removing any one series from scoring preserved a positive average. This does not account for repeated development screening.

[Exploratory residuals](development/formbands.csv) suggested a stronger penalty when less than half of the sampled line was in range on average. A [2.5 percentage point adjustment](development/formrule.csv) per eligible side, positive at or above half and negative below, improved Brier by 0.000251 and 0.000262. This threshold was informed by these same outcomes. Only 9 and 10 series improved. The net gain came from windows with multiple qualifying players, and the 1,000-unit version lost its advantage. Do not promote this adjustment or infer an optimal spacing rule. Run formrange16.py, formaim16.py and formspread16.py with the focuswall16.py caches, then formwin16.py, formtransfer16.py and formrule16.py.

### Is the firing player's identity important?

[Context audit](development/formcontext.csv) of the earlier half-strength refit shows that 802 windows in which only living CTs had fired recently contributed 83% of its held-map gain. Their contribution was positive in 16 of 16 series. The quiet carrier, no recent damage and early round groups also contributed strongly. Those groups overlap. A CT-only filter chosen after seeing the results would need an independent test.

[Training-only selection](development/formselect.csv) uses three groups of series within each training split. First estimate errors from the direct preplant model on held inner series. Use these errors to fit a signed probability adjustment for team formation with shrinkage and a five percentage point cap on the coefficient. Apply it to the outer forecasts without using outer outcomes to fit the adjustment. [Fold choices](development/formchoices.csv) index thresholds 0.1 through 0.9 from zero. The wider search repeats these nine choices for distances 1,000, 1,500, 2,000, 3,000 and 4,000.

* Choosing a threshold at 2,000 units improved round Brier by 0.000124 across teams and 0.000145 across maps. Both intervals include zero. Searching distance as well reduced both gains.
* Using a continuous score instead moved the incumbent from 0.150678 to 0.150479 across teams and from 0.152406 to 0.152200 across maps. For each eligible side take twice the average fraction in range minus one, with zero for an ineligible side. Subtract CT from T. Most gain came from multiple eligible players.
* Replacing the firing teammate with an average over all living teammates kept most of the improvement. The actual shooting assignments did not reliably beat that control, rotating orientation, moving the firing flag or using the earlier orientation. The evidence supports a formation signal during gunfire. It does not identify a particular player's reaction.

[Intermediate outcomes](development/formexchange.csv) use separate ridge refits on the 1,888 active preplant windows. First firearm HP damage within two seconds favored different conclusions by side. Adding the continuous score worsened prediction of T hitting first on both splits. Neither side showed a consistent improvement for first player loss within five seconds. Ties and no event count as negatives. These development comparisons reuse data that informed the candidate family. Keep the benchmark unchanged. Run formowner16.py, formcontext16.py, formselect16.py and formexchange16.py after formtransfer16.py.

### Is the formation signal explained by early CT defense?

[The CT-only breakdown](development/formfire.csv) found 251 early windows across 205 rounds before 40 seconds with no HP loss in the previous second and no estimated sight between the latest living CT shooter and an opponent at cutoff. These accounted for 63% of the earlier CT-only held-map gain. Estimated sight at cutoff cannot establish what was visible at the shot.

[Matched comparisons](development/formmatch.csv) used other rounds from the same demo, equal survivor counts and the same indicator of any estimated contact. Require clocks within five seconds and average equipment per survivor within 1,000 units on each side. Control windows had no firing in the last half second and no HP loss in the last second. Each round appears once per comparison. Among 97 pairs within the same 12-round block, T won 37.1% after CT fire versus 48.5% in controls. The difference in held-map prediction errors was −12.5 percentage points with a series interval from −25.4 to +1.3. Also matching estimated CT coverage at both sites left only 39 pairs and reversed the sign. Those estimates are too uncertain to support a recommendation to shoot.

[Formation timing](development/formgate.csv) uses average teammate geometry for each quiet player. When a living teammate fired in the previous half second, the fitted adjustment improved incumbent Brier by 0.000159 across teams and 0.000182 across maps. Moving the firing window back half a second reduced gains to 0.000077 and 0.000064. Applying formation on sides without recent fire was inconclusive. The contrasting groups differ in size and circumstances.

[Preplant refits](development/formdefense.csv) control for one-sided gunfire, recent health loss, timing and potential sight, then add CT coverage, approach speeds and opposing pressure at two regions learned from earlier rounds. The carrier's current route orders the sites. These features are available for 5,831 preplant windows and zero elsewhere. Adding formation still improved Brier by 0.000185 across teams and 0.000226 across maps. Actual shooter identity was again indistinguishable from averaging teammate geometry. This is development evidence for a spectator model. Run formfire16.py, formmatch16.py, formgate16.py and formdefense16.py after formselect16.py with forkpath16.py data.

### Where did early CT shots point?

In the 251 selected early CT windows, [shot geometry](development/formshot.csv) matched all 251 last shots. Excluding 19 origins inside modeled smoke, 171 of 232 firing directions crossed smoke before the first static surface within 2,000 units. Rotating yaw 30 degrees each way gave 20 crossings on average. Rotations change how quickly rays hit walls. Only one of 251 shots had a living opponent torso within five degrees on an open smoke-free line. The static mesh, interpolated torso, firing pose and smoke ellipsoid approximate geometry. They cannot identify bullet impacts, perception or intent. The 171 outside-to-smoke windows had a weighted 29.1% T win rate against 35.1% forecast across map folds. Other windows also showed forecast errors, so this does not isolate a smoke effect.

[Prior sight](development/formprior.csv) found no potential cross-team sight either way at nine half-second samples in 203 windows. Brief contacts can fall between samples. Across 843 [quiet teammate pairs](development/formturn.csv) in 224 windows with follow-up, average turning toward the shooter changed by −0.07 degrees against the preceding interval (series bootstrap −1.16 to +1.02). Follow-up averaged only 163 ms after the last shot, which may be mid-burst. These are retrospective spectator diagnostics. Run formshot16.py with embreex and formprior16.py and formturn16.py after formfire16.py, bulletpose16.py and poseprior16.py with smoke centers and map meshes.

### How much did walls explain?

[Matching unobstructed distance](development/lanecontrol.csv) substantially weakened the previous smoke result. Actual aim had 1,221 units of open space on average against 362 for ±30° rotations. Capping all three directions at the shortest length reduced the difference from 65.1 to 5.2 percentage points (26 versus 14 average intersections across 232 shots). This comparison covers only 199 units on average. Pairwise caps gave a 10.8-point gap. Neither comparison establishes intent.

[Movement around CT fire](development/lanemove.csv) used the broader development sample, with 576 surviving attacker pairs from 388 rounds. The attacker closest in angle to each shot slowed their approach by 3.38 units/s, compared with 3.36 for another attacker matched on range and prior movement. The smoke subset changed direction when restricted to early rounds' first 40 seconds. Last-shot sampling, survival selection and unknown perception limit interpretation.

[Preplant winner refits](development/lanewin.csv) added side-specific shot counts, lengths and survival, smoke intersections, and movement near the aim segment to the formation and site model. Overall Brier worsened by 0.000436 across teams and 0.000537 across maps, with postplant predictions unchanged. Smoke counts alone after shot controls worsened both splits. Interacting smoke with movement of the nearest surviving opponent had no clear advantage over a cyclic assignment (same opponent if alone). Keep the existing model. Run lane16.py and lanecontrol16.py with embreex after formshot16.py, then lanemove16.py and lanewin16.py with formdefense16.py outputs.

### Can a commentator name the teammate about to join?

At 1,235 first shots after 32 quiet ticks for the firing side, [spectator forecasts](development/burstjoin.csv) scored 3,804 teammates alive at the preceding pose samples. The label is any firearm discharge in the next second. Distance and side alone gave Brier 0.0654. Adding movement, health, opponent proximity, aim and estimated sight reached 0.0522 across both splits. Adding the opening shot direction reached 0.0520 across teams and 0.0519 across maps. Both incremental series intervals included zero. Prior aim performed similarly. Gain compares context probabilities on the same selected candidates, whose identities can differ between models.

Naming the highest probability teammate at 50% or higher produced 85 calls per split (6.9% coverage), with 26 false alarms across teams and 25 across maps. Mean predicted probability was 71.6% and 70.9%, respectively, against 69.4% and 70.6% observed. Median correct lead was 109 ms. **Only seven calls per split gave at least half a second of warning.** Too late for spoken prediction. The replay sample requires the round to continue through the next second. These forecasts use spectator information and cannot show that teammates were covering the same target.

Across broader individual burst starts, [quiet teammate follow-ups](development/relaytime.csv) were common with a clear static line toward the opponent nearest the firing direction, but 32 of 74 such follow-ups occurred within six ticks. [Turning toward the projected aim point](development/burstrelayturn.csv) showed no consistent advantage over rotated directions after accounting for earlier turns. Run burstjoin16.py, relaytime16.py and burstrelayturn16.py after burstpose16.py with finepose, poseprior, sightpast and pastview data.

### Moving the forecast before either teammate fires

[Pair forecasts](development/duocall.csv) start at 20,319 side snapshots with at least two living players and no firearm discharge by that side for half a second. Both named teammates must next fire 0.5–3 seconds later. Earlier shots and round endings without both shots count as failures. Of 145,134 pairs, 1,375 qualified (0.95%). Multiplying individual forecasts predicted only 0.50% on average. A direct pair model predicted 0.99%. Adding shared opponent angles, proximity, potential sight, static rays and aligned movement improved pair Brier by 0.000012 across teams and 0.000011 across maps. This is a small development gain for a rare event. The CSV compares each model with the direct pair model on that model's selected rows, with series bootstrap intervals.

The joint model's top pair cleared 20% in about 2% of snapshots. It forecast 32.5% on average but succeeded in only 71/397 team calls and 65/401 map calls. Correct calls gave 0.91 seconds median lead to the earlier shot. Too many false alarms for commentary. Using [allied positions alone](development/duosafe.csv), choosing the closest pair at every snapshot got 427 right versus 518 and 510 for the spectator model. Favoring coordinated movement reduced the ally-only count. Exact allied positions are a replay proxy.

[Damage audit](development/duodamage.csv) found only 155 of the 1,375 qualifying pairs damaged a common opponent by three seconds. This label cannot support a claim that two players focus fire or cover each other. Run duocall16.py, duosafe16.py and duodamage16.py after nextfire16.py with historical sight, discharge and gun damage caches.

### Will two teammates fire soon?

[Side forecasts](development/duohazard.csv) ask if the first two distinct shooters on a quiet side will both fire 0.5–3 seconds from now. Any earlier shot fails the lead requirement. This happened 858 times in 20,319 eligible side snapshots. Separating immediate fire from later shots improved development Brier over a direct logistic model by 0.00042 across teams and 0.00040 across maps. The three-stage model multiplies the probabilities of remaining quiet, then firing, then having a second shooter. Only training uses observed intermediate outcomes. Using the two strongest individual feature values, spacing and opposing step counts in two half-second bins gave Brier 0.03709 and 0.03716, gains of 0.00067 and 0.00063 over the direct model. Series intervals excluded zero for that combined change.

The top 400 step-model scores per split (a retrospective ranking) yielded 129 and 123 hits versus 110 and 109 for direct prediction. At a fixed 20% threshold, coverage was 3.7%, correct calls led by about 1.1 seconds and the model forecast about 28% against 26% observed. **549 and 560 false alarms** rule out a confident spoken call. Gain compares the direct model on each variant's selected rows.

[Utility and sight](development/duoutility.csv) help explain the timing problem. When two teammates could potentially see the same enemy, 29 of 33 sides fired too early. [Sound controls](development/duonoise.csv) found no clear improvement from estimating which teammates were in step radius over counting step emissions. Events were similarly predictive one half-second earlier. This supports using steps as spectator context. It cannot establish hearing or communication. Run duoutility16.py, duonoise16.py and duohazard16.py with duocall16.py prerequisites and demosound data.

### Does predicting two shooters identify an advantage?

[Round refits](development/duowin.csv) used three inner folds grouped by series inside each outer training split. Intermediate predictions for the outer test matched the previous step model. The winner baseline includes formation, site context and side eligibility. Adding probabilities for immediate fire, delayed fire and a delayed second shooter improved development Brier by 0.000027 across teams and 0.000010 across maps. Both series intervals include zero. Adding the underlying features directly worsened Brier by 0.000718 and 0.000694. Half-strength adjustments to the incumbent gave no clear improvement. All comparisons keep postplant predictions unchanged. Keep the incumbent.

[Residual checks](development/duoresid.csv) on 8,854 snapshots with both sides quiet found no stable association between the incremental step signal and round forecast errors. [First damage](development/duofirst.csv) gives a reason for caution. Among the 400 highest paired map-split alerts, the side more likely to have two shooters dealt the first firearm damage within three seconds 100 times and took it 135 times. Two tied and 163 had no firearm damage. The shortfall was concentrated on T. The counts do not establish that firing leads to disadvantage. Avoid calling a likely exchange an advantage. Run duowin16.py, duoresid16.py and duofirst16.py after duohazard16.py with formdefense16.py prerequisites and the incumbent forecasts.

### Who gets the first hit as players move out of cover?

[First-damage forecasts](development/gaprace.csv) cover 8,854 snapshots with both sides quiet for half a second and at least two survivors each. Predict each side dealing first firearm damage within three seconds, counting ties and no damage as neither. Adding static torso rays projected a quarter and half second forward to current geometry, movement, aim, steps and utility improved average side Brier by 0.000872 across teams and 0.000816 across maps. Reversed movement gained only 0.000019 and 0.000011. Explicit flags for missing projected teammate return angles added no clear value.

Of the top 400 forecasts per split (4.5% coverage), 219 and 216 were correct versus 202 and 198 with current geometry. The model averaged about 59% confidence and still made 181 and 184 false calls. Only 106 and 104 correct calls led by at least half a second. [Conditional direction](development/gapdirection.csv) improved by 0.00338 and 0.00257 Brier among 1,443 snapshots where exactly one side hit first. That subset depends on future events. Among hits delayed at least half a second, the map interval included zero.

[Historical projection checks](development/gappose.csv) found lower position error in all 16 series, yet only 357 of 858 new torso rays were predicted with 426 false openings. Separately, [projected return coverage](development/gapreturn.csv) found a teammate hit the shooter within one second in 4 of 12 newly exposed first-hit cases with a projected return angle versus 9 of 134 without. Sparse selected samples and static geometry limit interpretation. These are spectator estimates. Run gaprace16.py then gapdirection16.py and gapreturn16.py with projectray16.py data and quiet-side prerequisites. Run gappose16.py with embreex.

### Exposure shifts and round wins

[Nested preplant refits](development/gapwin.csv) trained first-damage models inside each outer split, with three inner folds grouped by series. Projected first-damage scores improved winner Brier over current-position scores by 0.000032 across teams and 0.000042 across maps. Neither projected contact nor its direction clearly helped over the formation and site baseline alone. Postplant scores stayed unchanged here.

[Residual analysis](development/gapresid.csv) suggested testing a [fixed adjustment](development/gapshift.csv) in both phases. Add one tenth of the change in the T minus CT first-damage forecast from projecting movement to the incumbent T-win probability. This exploratory choice improved development Brier by about 0.000058 in both splits, positive in 13 of 16 series each. Reversing motion gave little benefit. Leaving predictions unchanged for rounds containing the largest 1% of absolute shifts erased nearly all the improvement. Keep the incumbent pending further study.

[First alert per eligible round](development/gapalert.csv) at a summed score of 0.60 flagged damage within three seconds in 262 of 334 map-split calls (72 false alarms, 43.3% coverage). The clipped mean score of 0.836 exceeded the observed 0.784. Only 92 correct alerts led by a second versus 99 using current geometry alone. The sum can exceed one and should stay out of commentary.

> **Spectator replay, 70 seconds into the round** — Both sides have held fire for half a second. Watch for contact in the next three seconds.

The first map-split forward-only crossing in archive order scored 0.632 versus 0.294 for current positions. The first gun damage followed 0.656 seconds later. This is too little time to deliver the spoken line. Run gapalert16.py, gapresid16.py, gapshift16.py and gapwin16.py after gaprace16.py with incumbent and formdefense16.py inputs.

### Which end of a sightline matters?

[Separate projections](development/gaprole.csv) moved the observer's eye, the opponent's torso or both for every directed line on both teams. On held-out development maps, the three versions improved first-damage Brier over current geometry by 0.000561, 0.000495 and 0.000816 respectively. Both single-end projections beat reversed motion. Series intervals overlapped zero for the difference between the two roles. The exploratory round-win correction gained 0.000030, 0.000005 and 0.000058 respectively. Projecting both ends gave the largest point estimate. These are model comparisons and cannot assign individual credit.

[Extreme shifts](development/gapextreme.csv) show why a handful of exposures deserve review. Among the 89 largest absolute changes in the map-split directional score, the side favored by the change hit first 52 times and took the first hit 14 times. No one hit in 23 windows. Reversed motion picked 33 of the same 66 decisive cases. Those 89 snapshots accounted for about 98% of the round-win gain. The [concentration audit](development/gapdrop.csv) found that dropping any single map or series kept the gain positive, and those snapshots spanned 82 rounds. This retrospective ranking cannot trigger a real-time alert. Run gaprole16.py with embreex after gaprace16.py and run gapdrop16.py and gapextreme16.py with the gapshift16.py inputs. Joint projections were verified against the existing cache.

### A first-crossing rule for replay commentary

[Directional alert](development/gapcall.csv) uses the first eligible snapshot each round where projection changes the T minus CT first-damage score by at least 0.15 in either direction. The threshold was fixed for this development pass after earlier exploratory work. Favor the side gaining ground. The change itself is a score, and the favored side can still trail.

Across held-out maps, 51 of 83 calls were right (10.8% coverage of 772 eligible rounds, 11 opposite, 21 without damage). The selected side averaged 51.6% predicted versus 61.4% observed. At the same moments current geometry got 44 right, reversed motion 43 and the higher projected probability 53. Across teams those counts were 58 of 91, 47, 48 and 57. The paired map interval for the change rule versus current geometry touched zero. On maps, [opening geometry](development/gapedge.csv) identified a new potential line on 65 calls. One of those lines matched the first damage pair 37 times. Naming only the best aligned pair matched 32 times.

[Speaking time](development/gapvoice.csv) was the larger constraint. Only eight correct map calls had a full second before any shot. The first two map examples in archive order illustrate both outcomes.

> **70 seconds** — The CTs may land the next hit.

CT firearm damage followed 0.656 seconds later.

> **45 seconds in another round** — The Ts may land the next hit.

Neither side dealt firearm damage in the next three seconds. Keep these as spectator replay annotations. Run gapcall16.py, gapvoice16.py and gapedge16.py after gaprace16.py with nextfire and demosound data.

### Forecasting with time to speak

[Historical motion checks](development/gapdecay.csv) favored tapering velocity. Among survivors, mean horizontal error at one second fell from 63.59 to 58.73 units using 1.6 times the preceding half-second displacement. At 1.5 seconds, doubling displacement reduced error from 102.70 to 89.13. This position check omits wall collisions.

[Longer sightline projections](development/gaplong.csv) used those scales with static collision checks. A successful warning requires no discharge before one second and firearm damage within three seconds. Only 771 of 8,854 quiet snapshots qualified. Earlier shots stay in the denominator. Longer projections gave no clear improvement over quarter- and half-second projections. Separating the probability of staying quiet from subsequent damage improved Brier over direct short-range prediction by 0.000800 across teams and 0.000705 across maps. Each stage uses predicted probabilities at evaluation.

At the first 20% crossing per round, the short two-stage model covered 58.3% of eligible map-split rounds. It predicted 26.8% on average and got 132 of 450 calls right (29.3%). Median correct lead to the first shot was 1.55 seconds. Of 318 false calls, 120 had gunfire too early. Naming a side at a 10% threshold got only 74 of 534 calls right. Keep the spoken prediction disabled in the prototype.

[Step cues](development/gapwait.csv) offer another test. With an enemy inside the estimated step radius, 450 of 3,254 windows qualified versus 162 of 3,193 with steps only outside estimated reach. Movement, distance and utility could explain the difference. Run gaplong16.py with embreex, gapdecay16.py and gapwait16.py using gaprace16.py inputs, nextfire and demosound.

### Can estimated step reach screen out false calls?

[Filtering the first call](development/gapfalse.csv) for an in-radius step in each of the preceding two half seconds cut map-split false alerts from 318 to 211. Hits fell from 132 to 101. Precision rose from 29.3% to 32.4%, with coverage dropping from 58.3% to 40.4% of eligible rounds. This exploratory filter allows different sources and listeners and never retries a suppressed call. Across teams it retained 107 of 135 hits and left 203 false alerts.

[Matched windows](development/gapmatch.csv) illustrate the role of distance. With similar movement, nearest opposing distance, map, plant phase, utility and time, 162 of 1,463 in-range examples met the timing and damage target versus 90 outside. But the step source itself was about 681 units closer on average. Restricting that distance difference to 100 units left 18 versus 14 successes in 187 pairs. No inference about actual hearing follows.

[Refits](development/gaplisten.csv) compared estimated listeners with cyclically reassigned living teammates and earlier step cues. Neither comparison showed a clear gain. Adding just repeated step reach or smoke and flash indicators to the short two-stage baseline produced small, uncertain Brier changes. The full movement and sound model worsened map Brier by 0.000981. Retain the original baseline. Run gaplisten16.py, gapmatch16.py and gapfalse16.py after gaplong16.py with demosound and pastview data.

### When does teammate spacing matter?

[Reply audit](development/allyreturn.csv) starts with 84,608 player snapshots where a teammate was alive and the player's side had held fire for half a second. In 1,768 snapshots the player took the first untied firearm damage in the next three seconds. A teammate hit the shooter within one second in 105 of 470 cases with an ally under 250 units away, versus 5 of 372 at 1,000 units or more. Round end closed the reply window in 24 cases. A reply requires damage to the same shooter. Other forms of support go unmeasured.

Before knowing who would get hit, the risk of taking first damage without a teammate reply was nearly identical at the two distances (2.04% and 1.99%). [Ranking by growing separation](development/allydrift.csv) barely beat choosing the most distant teammate and won in 8 of 16 series. [Forecasts using own state](development/allyrisk.csv) improved Brier by about 0.000204 over the spacing baseline across both splits. Relative movement with the nearest ally added no clear gain against a different ally when available. No enemy locations enter these forecasts. Exact allied movement and side silence are replay proxies.

On the first map-split score of at least 5% per player-round, the nearest-ally motion model covered 33% of eligible player-rounds and forecast 9.0% on average. Just 215 of 2,543 calls were right, 111 with at least one second of lead. Keep this out of the player feed. For post-round review after an observed hit, ask “Could a teammate challenge the same shooter from where they were?” Run allyrisk16.py, allydrift16.py and allyreturn16.py with fireclock, readystate, pastview, projectray and gunlabels development data.

### Which teammate could hit back?

At 1,549 sampled injuries with at least one possible helper, a teammate damaged the shooter in the next half second just 102 times. [Ranking helpers](development/allypick.csv) with the existing model identified 93 of those 102 on held-out maps, versus 76 for the nearest ally. The model knew the shooter and victim at impact. The sample requires subsequent replay coverage. Neither this conditional ranking nor an observed reply establishes a reaction to the hit.

[Reconstructing a static eye-to-torso line](development/allyangle.csv) from poses one to eight ticks before damage plus aim alignment improved helper Brier by 0.001667 across teams and 0.001640 across maps. The map interval included zero. Extrapolating another 125 or 250 ms gave no clear advantage over reversed motion. Adding the geometry to direct victim-side round-win refits did not improve Brier. The new rays approximate static obstruction and do not update smoke or flash effects between coarse samples.

[At a 20% threshold](development/allyanglecalls.csv), the improved geometry identified 50 responding helpers in 106 map calls versus 34 in 95 for the original model. Mean forecast was 45.6% against 47.2% observed. Coverage was 6.8% and median correct lead just 125 ms. Use for replay review only. [Close exchanges](development/allyrace.csv) also showed risk. Among 465 helpers within 250 units of the victim, 45 hit the shooter and 44 took damage from that shooter within half a second. Run allyangle16.py with embreex, allypick16.py and allyrace16.py after impacthelper16.py and poseprior16.py.

### When a helper is also exposed

[Half-second exchange forecasts](development/allyduel.csv) distinguish a helper hitting the original shooter first, the shooter hitting that helper first, and neither or tied. Across 4,437 candidate pairs, a model using fine sightlines in both directions, angular separation, shooter aim change, weapon class and recent damage improved three-class Brier by 0.006402 across teams and 0.006218 across maps over the existing helper features. Most of the gain came from the helper's fine sightline and aim. Adding angular separation to all other features gained 0.000300 and 0.000338. Extending movement into the future did not clearly beat reversing it.

[Shot alignment](development/allyline.csv) put 54 of 56 follow-up hits within 15 degrees of the original victim from the shooter's perspective. Among helpers within 250 units of the victim and within five degrees, 34 of 143 took damage from the shooter and 15 damaged that shooter. Some did both. Range and other circumstances differ. The model uses pre-impact positions for the angular separation feature, while this descriptive check uses eye and torso offsets.

[Abstaining below 20%](development/allyduelcalls.csv) left 99 helper-first calls with 45 hits, and 32 shooter-first calls with 11 hits across maps. Average predicted probabilities were 47% and 34%. Median correct lead was 109 ms in each group. Use for replay review only.

[Observed exchange outcomes](development/allyresult.csv) were associated with round results. The victim's team won 51 of 96 helper-first cases and 9 of 48 shooter-first cases. Matching against neither on prior health, team sizes, plant phase and side gave differences of +15 and −13 percentage points. These outcomes were observed after impact. Severity, equipment and tactics could explain the differences. Run allyduel16.py with embreex, allyline16.py and allyresult16.py after allyangle16.py.

### Observed versus predicted teammate exchanges

[Injury severity checks](development/allyseverity.csv) compared the victim team's result against an out-of-fold forecast including injury severity, equipment, shooter health, range and team sizes. Across maps, the mean outcome minus forecast differed by 17.3 percentage points between 96 helper-first and 48 shooter-first exchanges. These groups depend on events after the injury. The association cannot establish what a different response would have changed.

[Nested round refits](development/allywin.csv) generated helper scores inside each training split using three groups of series. Outer predictions matched the original exchange forecasts. Adding the two peak scores to a direct injury and helper model worsened Brier by 0.000236 across teams and 0.000302 across maps, with intervals spanning zero. The result also failed to improve on the earliest sampled injury per round. Summing scores did not rescue the winner prediction.

[Helper ranking](development/allycal.csv) produced an unusually strong conditional result. Among 1,049 injuries with multiple potential helpers and no recent or simultaneous helper engagement under this filter, a helper hit first only 45 times. In those 45 cases the top-ranked helper matched the first responder on both splits. This needs a timing and baseline audit before interpretation. It does not support predicting a response on every injury. Run allycal16.py, allyseverity16.py and allywin16.py (with embreex) after allyduel16.py and impactvalue16.py.

### Auditing the 45 responder assignments

[Timing audit](development/allyaudit.csv) found 45 distinct first returns across 43 rounds, 24 demos and 15 series. Team and map splits tested the same events. No ties, duplicate credited returns or direct future inputs were found. Helper poses preceded the hit by one to eight ticks. The filter excludes helper fire or hits on opponents and hits from the injurer during the preceding 32 ticks, plus simultaneous fire or exchanges with the injurer. It requires knowing the injury and a later replay cutoff. With prior engagement allowed, the model got 82 of 90 multi-helper assignments right.

[Simple controls](development/allytrivial.csv) identified 31 of 45 responders by proximity to the victim, 35 by aim and 39 by prioritizing an open torso line then aim. [A fitted geometry model](development/allylag.csv) using just range to shooter and victim, aim and a static ray matched all 45. Moving poses back 125 or 250 ms lowered that to 42 and 41. This timing test freezes the impact roles and candidate roster. It does not provide advance warning.

Across all 1,049 eligible injuries, the map-split geometry model at a 20% threshold named 18 correct responders in 41 calls with 148 ms median lead. The perfect conditional ranking mostly reflects the small, selected set where a teammate actually hit first. Run allyaudit16.py, allytrivial16.py and allylag16.py after allyduel16.py with embreex.

### Expanding beyond sampled injuries

Re-parsing 35 scored development demos yielded 15,637 untied opposing firearm injuries in represented rounds, including 1,198 with less than half a second left. [Overlap checks](development/allcheck.csv) recovered all 1,594 earlier injuries with the same shooters, reply times, incoming damage times and engagement flags across 4,437 earlier helper slots. Using poses one tick before impact changed seven candidate sets and two eligibility decisions. Two multi-helper events lacked complete poses for the timing comparison.

[Expanded ranking](development/allrank.csv) trained on the earlier development samples with the same team and map exclusions. There were 8,340 additional qualifying injuries. On maps, the one-tick geometry model named the correct responder in 322 of 354 ally-first cases (91%), compared with 316 without a static ray, 298 prioritizing open lines then aim, and 263 picking the nearest teammate. With the more recent poses even the original group scored 44 of 45. The perfect result did not persist.

Repeated hits matter. The 322 correct assignments represented 225 distinct replies. Taking only the first new eligible injury in each round yielded 25 of 32 correct, tying nearest teammate. At a 20% threshold across all new injuries, the model called 361 times (4.3% coverage), got 138 right, missed 223 and averaged 38.1% against 38.2% observed. Median correct lead was 211 ms. These are additional events from the same demos. Training used poses 1–8 ticks before injury, testing used one tick. Run allhit16.py, allcheck16.py and allrank16.py with embreex. Event caches remain local.

### Counting distinct exchanges

[Repeated impacts](development/allburst.csv) explain why 399 qualifying ally-first injuries yielded only 270 distinct return hits. [Round endings](development/allshort.csv) were unusual too. Among additional eligible injuries with less than half a second left, 19 of 95 had an ally hit first, versus 335 of 8,245 with more time. Remaining time is only used for retrospective auditing.

[Refits](development/allspace.csv) used the expanded scored development demos with team and map exclusions. After each eligible injury, skip all injuries for the next 32 ticks. Of 4,434 retained cases, 176 had an ally hit first. On held-out maps, using positions, aim and static sightlines one and 17 ticks before injury identified 168 of those 176. Current geometry alone identified 163 and nearest teammate 134. [Paired checks](development/allpaired.csv) showed 39 wins and five losses versus nearest, with a series bootstrap interval of +11.6 to +28.1 percentage points. Requiring 32 prior ticks without an untied firearm injury also favored the two-frame model, 130 versus 103 of 138. Its five additional hits over current geometry are a small sample.

These scores rank teammates given a known injury. At a 20% threshold the two-frame model made 175 calls (3.9% coverage), with 64 correct and 111 false. Mean forecast was 39.5%, observed precision 36.6% and median correct lead 164 ms. Keep it for retrospective review. Run allburst16.py, allshort16.py, allspace16.py with embreex and then allpaired16.py after allhit16.py.

### Does anyone respond?

[Failure review](development/allmiss.csv) of the two-frame model's 111 incorrect map calls found just one wrong helper in an ally-first exchange. The original shooter hit a helper first in 24 cases and neither direction registered damage in 86. In 56 of those 86 the original victim and shooter exchanged further damage. [Movement filters](development/allturn.csv) on the single-frame rule gained precision by skipping fast helpers but lost about 42% of correct map calls.

[Training coverage](development/allgate.csv) mattered. Excluding held teams and maps sometimes left one training series with the 35-demo archive. Those inner calibration folds separated rounds. [Adding 48 training-only demos](development/allgateextra.csv) supplied 20,640 more firearm injuries before eligibility filters. The same outer splits now had at least 23 training series across teams and 15 across maps. All inner calibration folds separated whole series. The scored set remained 4,434 non-overlapping injuries.

Using the peak candidate score to predict any ally-first response improved map Brier from 0.031884 to 0.030714 with the additional training data. Calibration within training folds gave 0.030379, an uncertain further gain. At 20%, the calibrated model predicted 38.3% on average and 84 of 227 alerts had an ally hit first. It named 81 correctly, with 146 misses, 5.1% coverage and 172 ms median lead. The history model using health, approach and prior injuries did not clearly improve Brier. Run allmiss16.py, allturn16.py, alltrain16.py, then allgate16.py without and with --extra using embreex after allspace16.py. The old_peak comparison uses original scores. The min_series column describes the current run.

### Can the injured player answer immediately?

Across [4,434 spaced injuries](development/allcontinue.csv), the original pair exchanged more firearm damage within half a second 2,538 times. Only 96 of 176 helper-first hits preceded further damage in the original duel or happened without such damage. Treat these as separate events.

[At-impact forecasts](development/allcompete.csv) use the spectator damage record including remaining health and weapon class. The 1,223 lethal hits trivially rule out another exchange in this sample. Among **3,211 surviving hits**, the injured player damaged the shooter before taking another hit from them in 736 cases. Adding aim for both duelists one and 17 ticks before impact improved map Brier from 0.17095 to 0.15202 (series bootstrap gain 0.01584–0.02226) and team Brier from 0.17082 to 0.15158. One tick alone scored 0.15213 on maps and 17 ticks alone scored 0.15953. Most information appears to be current alignment. The same features barely changed the helper forecast.

At 40% on maps the two-frame model flagged 332 surviving hits (10.3%), with 164 correct, 168 false and mean forecast 48.0%. Median lead was just 62.5 ms. These hits may reflect shots already underway. Use replay language like "Both were already lined up when the first bullet landed" only when both angles support it. Do not infer perception or a reaction to damage.

[Round comparisons](development/alloutcome.csv) excluding helper exchanges associate the victim hitting back first with more wins than quiet duels, even on first eligible hits matched on side, living counts and health bands (+10.5 points, 86 matches with team health included). These matches use pre-hit health and leave survival confounded. The teammate association changes sign across controls. Neither estimates what a player should have done.

After allgate16.py --extra run allcontinue16.py, alloutcome16.py, allseverity16.py and allcompete16.py with embreex. Gains compare against the impact model. Development only.

### Does anticipating return fire help predict who wins?

[Timing](development/alltiming.csv) limits interpretation. Exchanges with more duel damage within six ticks account for 67% of the improvement in return-fire Brier. Shots may already be in flight or underway. [Survival controls](development/allsurvive.csv) change the round story. In 1,147 of 1,773 quiet cases the victim died on impact. Restricting to survivors and matching the first eligible hit per round on side, live counts, remaining health, shooter health and team health left a 1.45 percentage point gap across 73 matches. Omitting one series at a time moved it from −2.22 to +6.65 points. The comparison population changes with each restriction.

[Round forecasts at injury](development/allvalue.csv) cover 3,211 surviving hits in 769 rounds. With team and map exclusions, side, clock, live counts and team HP scored 0.18166 Brier. Only the victim HP was updated at impact. Adding injury details, prior activity and helper geometry reached 0.17711. Direct aim reached 0.17606. Adding three forecasts of the next half-second to direct aim reached 0.17592. Those forecasts cover return fire, teammate support and duel continuation, trained with four inner folds separating series.

The extra gain over direct aim was 0.00014 on both splits. Both series bootstrap intervals include zero. Even the combined improvement over the impact model was uncertain on the 608 rounds whose first eligible injury was survived. Use aim for describing duels. Keep the general round benchmark unchanged because these forecasts cover a different set of moments. Run alltiming16.py, allsurvive16.py and allvalue16.py after allcompete16.py with embreex.

### Pause and predict

Run dueldesk16.py after allcompete16.py and allgate16.py --extra. Open outputs/chimera16/dueldesk_local/index.html locally. Choose a demo, pause at a listed tick and open the reveal after making your own prediction. The deck uses held-map development forecasts. It flags 539 of 4,434 eligible moments across 35 demos. Uncheck the filter to inspect missed opportunities. The deck contains spectator knowledge. For private review use only your own recording and ask where your crosshair was before the hit and what cover you could see.

For example, the first flagged moment in demo 1 shows CT1 hitting T1, leaving 62 HP. The model gives T1 a 48.5% chance of hitting back first and any teammate a 22.3% chance of hitting CT1 before CT1 damages a teammate. T5 ranks highest. At +188 ms CT1 damages both T1 and T5. Both flags miss. Across [20 overlapping map flags](development/alljoint.csv), both named predictions succeeded once. The probabilities describe separate exchanges and can overlap.

[Lead-time audit](development/alllead.csv) counts a correct call as timely only when the first predicted damage occurred at least 200 ms later. Of 227 teammate flags, 146 were wrong, 44 correct but late and 37 timely. Of 332 return flags, 168 were wrong, 149 correct but late and 15 timely. At 300 ms those timely counts fell to 22 and five. Even these numbers assume zero delivery delay. Keep the feature in replay review. Run alljoint16.py and alllead16.py to reproduce the audits.

### Before anyone loses health

[Opening forecasts](development/gapopening.csv) start at 2,020 sampled moments in 621 development rounds. All ten players have 100 HP and nobody fired in the last half second. The target is opposing firearm damage between 0.5 and 3 seconds from now. Earlier damage counts as a miss. The any models train on all damage within three seconds, while early models train directly on the timing requirement. Both are scored on timely damage.

On held maps, the first forward early forecast above or equal to 30% flagged 60 rounds. In 24, damage came on time (median 1.84 seconds), including 19 with at least half a second before the next recorded shot. Four were too fast and 32 had no damage within three seconds. Mean forecast was 44.6% against 40% observed. Across all windows the current-state model scored 0.06958 Brier versus 0.06987 for projected sightlines. The difference was uncertain. The longer lead comes with many false alarms.

[Broader replay alerts](development/gapquiet.csv) allow prior damage. With two seconds free of firearm discharges, the first forward score reaching 0.60 gave 171 hits within three seconds in 225 map calls. Only 69 left half a second before the next shot as well. [At identical moments](development/gapcallsplit.csv) selected by the original forward rule without that extra silence filter, projected sightlines improved map Brier by 0.02761 over current state. The improvement shrank to 0.01082 with an interval crossing zero when current state selected the moments. The forward score overestimated the hit rate by 5.2 points on its own calls even after clipping. Avoid quoting it as a probability.

Run gapopening16.py, gapquiet16.py and gapcallsplit16.py after gaprace16.py, gapalert16.py and nextfire16.py. All are spectator tests.

### A warning before the next shot

The [warning experiment](development/gapwarning.csv) starts after 32 ticks without a firearm discharge, with at least two players alive per side. A successful warning requires at least 32 more ticks before the next discharge anywhere and opposing firearm damage by 192 ticks from the forecast, at or after that discharge. Different players can produce the two events. The rule does not require an opening fight. Earlier damage in the round is allowed.

A four-way model separates a timely hit, an untimely hit, shots without opposing damage and no recorded gunfire or damage. On the same 8,854 scored development windows, this reduced map Brier from 0.093798 to 0.092360 versus a binary model using identical current features. Series bootstrap gain was 0.00114–0.00177. Team Brier fell from 0.093404 to 0.091898. Adding projected sightlines, recent shots and step counts to the four-way model gave no clear further gain. The damage model targets a different event and serves only as a check on using a damage score directly for advance warnings.

At the first 30% crossing per round, the four-way current-state model made 502 map calls in 772 eligible rounds. Of those, 211 met both requirements. Another 58 included damage but missed the timing rule, 94 had shots only and 139 had neither. The model averaged 42.4% against 42.0% observed. Median leads among successes were 1.17 seconds to the shot and 1.48 seconds to damage. The binary model made 462 calls and 186 successes. These thresholds select different moments. Use this as a replay question given the 291 misses.

Run gapwarning16.py after nextfire16.py and the gaprace16.py prerequisites. Run warningdesk16.py after dueldesk16.py and gapwarning16.py. The local index then links to warnings.html. In the first example at tick 5088, the forecast is 48.6%. The next shot follows 1.594 seconds later and damage follows at 1.672 seconds.

[Round advantage](development/gapadvantage.csv) separately models each side landing first damage with long or short notice. Tied hits carry no direction. Add 0.1 times the change in T minus CT probability from projecting movement to the retained benchmark. The timely component improved full-development Brier by 0.000050 on teams and 0.000044 on maps. Reversing motion gave no gain. Leaving the benchmark unchanged for entire rounds containing the largest 1% of timely shifts reduced gains to 0.000007 and 0.000014. The team interval now includes zero. Run gapadvantage16.py after the same prerequisites and territorymix16.py. This exploratory correction remains disabled.

### Does the first shooter land the first damage?

[Identity audit](development/gapidentity.csv) of the frozen 30% current-state alerts found that among 211 timely map successes, 146 had the same unambiguous first shooter and first damage dealer. A teammate landed the first damage in 18 cases, an opponent in 42 and five had ties among shooters or damage dealers. Only 87 of the 146 matched on the same tick. The original forecast predicts timing anywhere on the map. It cannot tell a commentator which player will connect or whether two events belong to the same duel. Run gapidentity16.py after gapwarning16.py.

### Can commentary name the pair in advance?

[Ranking every living opposing pair](development/gapname.csv) at the same 502 map alerts got 52 exact shooter and victim calls right, with 0.94 seconds median lead to the shot. The shooter had to fire first and deal the first firearm damage, with a unique victim. Only 145 events qualified after excluding one multi-victim tie. The model identified 66 shooters among those 145 and got 52 victims right within those 66. Aim alone got 23 pairs, nearest distance with aim breaking ties got 39, and multiplying aim and distance scores got 44. The eight additional successes over that combination were uncertain across series. Forward and reversed movement projections also got 52. Keep names out of these warnings.

[Giving the model the true shooter](development/gaporacle.csv) as a diagnostic let distance identify 97 victims and aim identify 93 across 146 cases including the tied victim event. This suggests more room to improve shooter selection. [Retrospective team results](development/gapwho.csv) show 91 wins in 146 rounds when the first shooter dealt first damage and 19 in 42 when an opponent did. Restricting to equal living counts and at most 50 HP difference reduced that comparison to 37/57 versus 11/18. Small groups and selection by future outcomes rule out a recommendation to shoot first.

Run gapname16.py, gaporacle16.py and gapwho16.py after gapwarning16.py. The pair model trains on attributable events in other series and ranks candidates on all fixed calls. Scores are conditional rankings.

### Does training on misses identify the next shooter?

[Next-shot rankings](development/gaptrigger.csv) use training windows with a unique first discharge within three seconds, including misses. They are evaluated on the same 502 map calls, including 139 without a shot and five with ties. Of the 358 remaining calls the player model identified 115 shooters, rising to 116 with recent motion, steps and firing history. Adding the opponent best aligned by distance and aim reached 130, but substituting a different living opponent still reached 127. The prior pair model identified 134 and gave at least half a second of lead on 108. On teams, that model and the new opponent model both identified 132. Keep the prior ranking for comparison. None is reliable enough for a named alert.

[Prior discharges](development/gaprepeat.csv) offer little help here. Among the 145 map events meeting the strict pair criteria, nine first shooters had fired in the preceding two seconds versus 8.8 expected from randomly choosing a living player on their side. [Movement](development/gapmove.csv) was more informative in this selected subset. Only 33 of 145 covered at least 160 units per second over the previous half second, versus 35.7% of candidates under uniform selection. This describes movement before these events and cannot establish a benefit from slowing down.

Run gaptrigger16.py, gaprepeat16.py and gapmove16.py after gapname16.py. The pair and next-shot approaches differ in features and training examples, so their difference cannot isolate the effect of including misses.

### Do missed shots teach the model who is about to engage?

[Holding pair features fixed](development/gapsupervise.csv), the original model identified 134 next shooters on 502 map warnings. Keeping true pair labels where available and filling in the most aligned nearby enemy for other unique shots reduced that to 124, with 47 exact pairs versus 52. These are guessed targets. The result leaves open whether unlabeled shots can help without assigning an enemy. Adding other opponents' aim and mutual alignment to the original model gave 54 exact pairs on maps and 53 on teams. Both improvement intervals include zero.

[Speed matching](development/gapbrake.csv) narrowed the apparent movement difference. Among 112 qualifying map shooters with alternatives within 25 units per second of current speed, 7.1% slowed by at least 75 units per second versus 6.6% of matched alternatives. The evidence does not distinguish braking from already moving slowly. [Aim geometry](development/gapthreat.csv) showed stronger alignment toward the victim than the reverse in 101 of 145 qualifying map exchanges. The advantage in maximum outgoing versus incoming alignment was concentrated in the half second to one second before gunfire. Geometry includes blocked angles. These retrospective comparisons cannot establish perception.

Reproduce with gapsupervise16.py, gapbrake16.py and gapthreat16.py after gapname16.py. Movement uses displacement over successive half seconds.

### Can a shot teach us something without naming its target?

[Label audit](development/gaplabels.csv) found 4,815 unique next shots at least half a second away across the development pool before fold exclusions. Only 1,778 qualified for strict pair training. No first discharge repeated across these windows. [Random baselines](development/gapprior.csv) gave about five exact map pairs whether choosing a shooter first or drawing uniformly from all directed pairs.

[Conditional pair model](development/gaplatent.csv) assigns probability across living opposing pairs. When the victim is unknown, training credits the sum over every opponent of the actual shooter. Restricting this mixed training to shots at least half a second away increased correct map shooters from 131 to 135 across 502 alerts and exact pairs from 54 to 56. The team split improved from 133 to 138 shooters. Both shooter accuracy intervals for the change include zero. Shooter picks sum over opponents and can differ from the shooter in the highest scoring pair.

Among the 358 map alerts with a unique next shooter, conditional log loss improved from 1.753 to 1.684. But [reducing confidence](development/gapsoft.csv) in the pair-only model with temperature 1.5 gave 1.671 without changing a single pick. Mean top confidence fell from 49.0% to 38.2% against 36.6% accuracy. This exploratory sweep shows why a lower loss alone cannot establish better player identification. No temperature was selected for use. Run gaplabels16.py, gapprior16.py and gaplatent16.py after the fixed warning and pair experiments, then gapsoft16.py.

### Who fires next and who fights whom?

[Training-only calibration](development/gaptemp.csv) used three inner folds separating series and all eligible unique discharges in the outer training set. On 358 map alerts with a unique shooter, pair-only log loss fell from 1.753 to 1.670. The model incorporating shots without victim labels scored 1.678 after calibration. The paired interval for the difference included zero. Neither forecast estimates whether a shot will happen.

[Watching two players](development/gapwatch.csv) with the latter model included the next shooter in 210 of 358 unique cases, or 210 of 502 total map alerts. Of those, 159 left at least half a second before the shot. Nearest opponents covered 177 shooters. Choosing one per side by aim and distance covered 205, close enough that the difference is uncertain.

[Predicting an opposing pair](development/gapduowatch.csv) asks a different question. Adding the two directions of each pair and taking the highest sum identified 166 pairs with firearm damage in either direction within three seconds. Picking the top two shooters identified 135 and sometimes chose teammates. Of the 166 successes, only 37 involved damage in both directions. Requiring a pair score of at least 0.5 left 103 successes in 239 alerts, including 72 with at least half a second before the next shot. Treat the score as a ranking. Never describe it as a duel probability.

Run gaptemp16.py, gapwatch16.py and gapduowatch16.py after gaplatent16.py. The later model uses training shots at least half a second away and the evaluation retains all fixed alerts.

### Predicting a fight directly

[Direct pair forecasts](development/gapdual.csv) include 163,806 living opposing pairs across 8,854 quiet development windows, including those without later shots. A hit means either player damages the other with a firearm in the next three seconds. On maps, projecting movement reduced pair Brier from 0.010684 to 0.010496 (series bootstrap gain 0.000158–0.000224). Reversing motion reduced it by just 0.000022 with an interval spanning zero. Projecting forward also helped on teams. Each pair counts equally, so windows with more players alive carry more weight.

At the original 502 map alerts, projected movement found only one extra correct pair over current features, 166 versus 165. [Adding both players' distance-weighted aim scores](development/gapdualbase.csv) found 159 versus 119 for nearest opponents. [Counting the actual encounters](development/gapdualcount.csv) showed why picking a single pair misses so much. Only 269 alerts had opposing firearm damage at all. Of those, 121 involved more than one pair.

Letting the projected model choose its own first 30% crossing gave 545 map calls in 772 rounds. Of these, 239 were right and 306 were false alarms. Mean confidence was 54.1% against 43.9% observed. Median lead to pair damage among successes was 0.70 seconds. Only 114 calls were correct with at least half a second before the next shot anywhere. The extra hits come from a different alert policy and do not establish better player selection. Run gapdual16.py, gapdualbase16.py and gapdualcount16.py after gaplatent16.py.

### Can nonlinear forecasts cut false alarms?

[Boosted trees](development/gaptree.csv) used the same pair features, training exclusions and three-second outcome as logistic regression. [On the same 163,806 map pair examples](development/gaptreeaudit.csv), Brier with movement projections fell from 0.010496 to 0.010338. The series bootstrap gain was 0.000036–0.000313. Both models named 166 correct pairs at the original 502 alerts.

At each model's first 30% crossing, the trees gave 240 correct and 247 false map alerts, compared with 239 correct and 306 false for logistic regression. Mean tree confidence was 49.0% against 49.3% observed. Coverage fell from 70.6% to 63.1% of eligible rounds. These calls occur at different times. Only 109 tree successes had half a second before the next shot, down from 114. Raising the threshold to 50% gave 165 correct out of 256 but only 47 with that much warning.

[Of the 306 logistic misses](development/gapdualmiss.csv), 118 had no shot and 99 had shots without opposing damage. In 61 a named player fought somebody else and in 28 the damage involved other players. Predicting whether any damage follows remains important.

[Connected fights](development/gaplinked.csv) give a second replay exercise. At the original map alerts, asking which two pairs share a player found both pairs in 35 of 96 cases where this was possible. Taking the two highest scores without that constraint found 27 connected fights. Coverage of at least one correct pair fell from 206 to 203 of 502. This does not establish that either player was trying to help a teammate.

Run gaptree16.py and gaptreeaudit16.py after gapdual16.py. gaplinked16.py and gapdualmiss16.py audit the original logistic model.

### Separating time to react from the chance of a fight

[Timing audit](development/gaptreelag.csv) attributes 60% of the projected tree model's map Brier gain to shots less than half a second away and another 21% to shots in the next half second. For shots one to three seconds away, the gain was uncertain. [Timing against the two named players](development/gaptreeshot.csv) instead of the first shot anywhere recovered just five successes among the 487 map calls. Other players firing early explain little of the problem.

[Two-stage forecasts](development/gaptimely.csv) multiply the probability of no discharge in the next 31 ticks by the chance of damage between the named pair within three seconds given that quiet period. Both models use only information available at the cutoff. The evaluation includes early shots as failures. On maps, timely pair Brier improved from 0.008307 with a direct current-state model to 0.008291 with projected motion and 0.008219 with two stages. The latter also includes pooled features across all players, so the difference cannot be attributed to splitting the task alone.

[First alerts per round](development/gaptimepolicy.csv) at a 20% two-stage threshold produced 115 timely successes in 473 map calls, including 40 newly successful rounds and 34 lost relative to the 30% damage rule. The median successful lead was 1.02 seconds before the next shot. The team split improved from 109 to 127. Both paired intervals for extra successes include zero. The 358 unsuccessful map calls still preclude live recommendations. Run gaptreelag16.py, gaptreeshot16.py, gaptimely16.py and gaptimepolicy16.py after gaptree16.py.

### Does the rest of the round help predict a fight?

[Adding the maximum and sum of each feature across all opposing pairs](development/gapcontext.csv) reduced timely pair Brier from 0.008291 to 0.008230 on maps and 0.008281 to 0.008193 on teams. This direct model and the earlier two-stage model had similar scores. At their own first 20% crossings, the direct model with full context gave 127 timely successes in 437 map calls versus 105 in 414 without that context. Of the 127, 71 left at least one second before gunfire. The two-stage model gave 115 in 473. [Scoring identical pairs at the two-stage alerts](development/gapcontextcheck.csv) found no clear advantage for any alternative. Those calls were selected by the two-stage model.

[When the strongest alternative shared a player](development/gapother.csv), 86 of 328 map alerts succeeded versus 29 of 145 when neither player overlapped. Directly adding maxima from pairs sharing a player barely improved Brier over using disjoint pairs. Neither comparison establishes coordination. Global summaries can also encode how many players are alive and how close the next shot is anywhere.

[Requiring a full second](development/gapsecond.csv) gave 63 successes for the earlier two-stage model versus 58 for the direct pair-only model. On the 368 rounds where both alerted, the counts were 59 and 56. Run gapcontext16.py and gapcontextcheck16.py after gaptimely16.py. gapother16.py and gapsecond16.py audit the earlier policies.

### Is the model picking better pairs or better times?

[Holding the 437 map alert times fixed](development/gapswap.csv), the model using all pairs gave 127 timely successes. Substituting the original pair-only ranking still gave 125, up from 105 at its own times. [Of the 76 rounds where the global model alerted later](development/gapwhen.csv), it was a median 15 seconds later and picked the same pair only eight times. It found 29 successes versus 12. These are usually different encounters within a round. The 236 rounds with identical alert times gave 71 successes each.

[Feature controls](development/gappool.csv) show that simply including living counts on each side, ordered by size, recovered 126 map successes but only 110 on teams. Summing features across pairs recovered 129 on maps and 126 on teams. Using only maxima recovered 111 and 112. Counts alone explained about 60% of the map Brier gain and 45% on teams. [Shots by players outside the pair](development/gapoutside.csv) in the first 31 ticks without either named player firing accounted for just 9% and 6% of the respective gains, with intervals spanning zero. This evidence supports selecting useful replay moments. It does not establish that the model recognizes coordination.

Run gappool16.py after gapcontext16.py, then gapswap16.py. gapwhen16.py and gapoutside16.py audit the earlier context forecasts.

### Round phase and concentration of fight risk

[Adding averages across opposing pairs](development/gapphase.csv) to the named pair, elapsed time and living counts improved timely pair Brier by 0.000031 on maps and 0.000040 on teams. The first 20% crossing yielded 131 timely successes in 445 map calls, 78 with at least one second before the next shot. The time and count control gave 116 in 435. [For summed features versus counts alone](development/gapstage.csv), most of the improvement came after at least one elimination. Full 5v5 gains over counts were uncertain.

[Round outcome diagnostic](development/gapexposure.csv) assigns each player the sum of predicted timely fight risks involving them. Within each side, divide each sum by the team total and add the five squared shares. Higher values mean fewer players account for most predicted fights. At the first eligible quiet moment of each round, larger T relative to CT concentration was associated with more T wins than the benchmark predicted.

[Adjusting for living counts, health, equipment, elapsed time, map, benchmark probability and total fight risk](development/gapadjust.csv) left a 3.1 percentage point association on maps and 3.3 on teams per standard deviation of remaining concentration difference. In 735 full 5v5 rounds the map estimate was 3.4 points. Omitting one series and refitting the controls gave 2.8 to 4.0 points. These are exploratory correlations on the same 16 series, with bootstrap intervals holding controls fixed. They do not measure a forecast improvement or justify advice to concentrate players.

Run gapphase16.py, gapstage16.py and gapexposure16.py after gappool16.py. gapadjust16.py also uses the retained round forecasts from territorymix16.py.

## Around the corner

Run [gaplanes16.py](gaplanes16.py), [gapcue16.py](gapcue16.py), [gaplead16.py](gaplead16.py) and [lanedesk16.py](lanedesk16.py) from the repository root with the local development caches. The exporter uses the [viewer template](lanedesk16.html) and writes `outputs/chimera16/dueldesk_local/lanes.html`. All 332 forecasts stay on this computer. Open the file directly. The left and right arrows navigate, and R reveals the replay outcome.

The exercise asks which two opponents might exchange firearm damage within three seconds. Pause at the recorded tick and compare the three probabilities. The route model projects the last half second of movement straight and through 45° turns, checking static rays every half second up to 1.5 seconds. One player holds position during each projection. The other models use the same current information without projected lanes or reverse movement in the projection.

**Example from the first card.** On Nuke, round 2, tick 15123, the tested rays between T2 and CT2 are blocked. Continuing T2’s movement could open a line to a stationary CT2 in half a second. Projected routes raised the model estimate from 40.6% to 75.7%. CT2 hit T2 0.42 seconds later. T2 had other potential cues, including a step by CT1 within the reported radius a quarter second before the forecast. The demo cannot establish what T2 heard or why they turned.

Select any living player to inspect four half-second intervals of movement, changes in facing, shots, health loss, potential sight, smoke, possible flash effects and opposing footstep events within the recorded radius. The display uses information available through the cutoff. Only the outcome reveal uses later damage. The diagram shows top-down movement without wall or floor geometry. The spectator can inspect both teams’ hidden positions. Keep the forecast out of player advice.

### What worked

[Pair-level evaluation](development/gaplanes.csv) covered 201,238 living T–CT pair snapshots with 4,121 damage events. Each pair counts once per snapshot, including when both players deal damage. The two snapshots nearest each other in a round are at least five seconds apart. The base model includes current distance, facing, closing speed, phase, sight, smoke, prior contact and recent gunfire.

| Three-second pair Brier | Teams excluded | Teams and map excluded |
| --- | ---: | ---: |
| Base | 0.014685 | 0.014732 |
| Reversed projection | 0.014648 | 0.014700 |
| Forward projection | 0.014056 | 0.014095 |

Forward projections improved Brier over both controls in all 16 series on both splits. The held-map gain over base was 0.000637 (95% paired series interval 0.000551 to 0.000728). Average precision rose from 0.436 to 0.473. This is a different target and prevalence from round wins.

For the exercise, all eight current rays between the two players are blocked, the pair has no recent recorded contact, neither has fired in half a second and a projection opens at least one line. Take the highest-scoring eligible pair at the first 50% crossing per round. Among 774 scored rounds across 35 demos, 708 had an eligible pair and 332 triggered. Of those, 216 were correct with a median 0.89 seconds to first damage. Another pair can fight earlier.

[Timing test](development/gaplead.csv) combines the probability of damage by three seconds with a second estimate for damage first arriving one to three seconds ahead. Retrospectively matching 332 alerts improved timely calls from 97 to 109, while misses rose from 116 to 124. A fixed 0.40 cutoff on the average score produced 317 alerts. Of 103 timely hits, another pair took damage first in 34 and only 53 left a full second before anyone fired. Use the score to prioritize a camera. A spoken prediction can arrive late.

[Footstep review](development/gapcue.csv) selects the first qualifying call separately within each subgroup. With a one-way step in range, no sampled prior sight between the pair and no shots from either in the preceding two seconds, 85 of 125 calls were correct. The potential listener hit first in 55 cases and took damage first in 30. With a current modeled smoke intersection, only 21 of 51 calls were correct. Projections also helped without any of the measured cues. The sound event records a radius. Occlusion, masking and actual receipt are unresolved.

### Compare two camera choices

The viewer has a **Routes + weapon and aim** option after running [gaplanesmoke16.py](gaplanesmoke16.py) and [gaplanehold16.py](gaplanehold16.py) before [lanedesk16.py](lanedesk16.py). It includes the held item, clip count and reload flag for each living player across four half-second intervals. These are coarse demo fields. Weapon equip animations and recoil can affect the next shot.

The new model trains specifically on blocked pairs with projected openings. It tests whether a player holding their aim would cover the opponent at the first clear point on each path. It also uses recent fire, estimated flash impairment and the equipment of both players. Both options keep the first 50% crossing rule. The viewer shows the other score for that same moment, even if the other model chose a different call.

| Held-map development replay | Original routes | Routes + weapon and aim |
| --- | ---: | ---: |
| Brier on 2,534 quiet projected pairs | 0.18631 | 0.17504 |
| Correct pair calls | 216 / 332 | 230 / 338 |
| Correct with at least a second to spare | 97 | 102 |
| Misses | 116 | 108 |
| Mean probability on selected calls | 65.2% | 64.7% |

[Paired comparison](development/gaplanecompare.csv) shows the same call in 232 rounds. The two models picked different pairs in 58 of the 292 rounds where both issued a call. The Brier improvement was 0.01127 with a 95% series interval of 0.00639 to 0.01592. The difference in precision was less certain at +3.0 percentage points with an interval from −0.3 to +6.5. The original model remains the default.

[Refitting on projected openings](development/gaplanehold.csv) with the original inputs alone reached 0.17793. The other features improved that by 0.00289. [Smoke comparison](development/gaplanesmoke.csv) found that keeping the modeled smoke crossing in a refit that also controls for fire and flash improved Brier by 0.00633. Smoke can overlap an already blocked ray. Treat it as context only.

[Transfer to 45 additional development series](development/gaplanetransfer.csv) trained the original models using only the usual 16 series, excluding both team names in each test series. Forward projections beat both controls on all 45 series across 280,804 pair snapshots. In the quiet projected subset the original route model called 309 correct pairs in 490 attempts. The base model called 109 in 160 attempts. The route model covered more rounds with somewhat lower precision. The revised model scored 0.16728 Brier on 3,663 quiet projected pairs and called 319 of 477 correctly. The extra value of projecting aim beyond measuring current aim was unclear in this pool. Maps and events can overlap between pools.

**Name the pair, leave the first hit open.** [Calling the shooter](development/gapnamefirst.csv) on the 332 original held-map calls got 122 right, 93 wrong, one tie and 116 without damage. Only 52 correctly identified the shooter at least one second early. Run gaplanecompare16.py and gaplanetransfer16.py for the camera comparisons, then gappairside16.py and gapnamefirst16.py for the directional test.

### Which teammate should the spectator watch?

Run [gaplaneally16.py](gaplaneally16.py) after gaplanehold16.py, then rerun lanedesk16.py. Choose **Alternate camera** in Around the corner. These 34 comparisons all use the original call time. A player in the forecast had no sampled potential sight of an opponent in two seconds, but a teammate has a potential line now. If several teammates qualify, pick the one most closely aligned with that opponent.

In the first comparison on Ancient, T4 has a potential line to CT3. T2 had no sampled sight of CT3. Switching to T4 catches CT3 damaging T4 one second later. The original T2–CT3 pair deals no firearm damage to each other within three seconds.

[Switching the camera](development/gaplaneally.csv) recovered 17 hits and lost three on held maps. Of the 34 changes, 27 new pairs exchanged firearm damage, compared with 13 original pairs. Across all 338 revised calls, this increased correct pairs from 230 to 244. However, 23 of the 27 successful switches had damage within half a second. Correct calls with a full second of lead fell from 102 to 99. On the other 45 development series, correct calls rose from 319 to 335 of 477 and timely calls fell from 126 to 122. Use this to inspect an encounter that might already be underway. The alternate pair has no displayed probability.

[Following the fight](development/gaplanefate.csv) adds a second question for review. How long did the advantage last? On held maps the 338 revised calls included 198 pair kills within three seconds. A teammate killed the killer in the next two seconds in 28 cases. In 38 cases the round ended before the full response window elapsed. Route cards now reveal the kill and any qualifying trade after you choose to see the result. Kills can come from any weapon or utility. Firearm damage still determines the camera score.

[Calls for an untraded kill](development/gapconalert.csv) are less reliable. At a separate 50% threshold on either player killing the other without a quick trade, the teammate angle model got 107 of 181 held-map calls right. There were 61 without a qualifying kill and 13 with a trade. Naming the side at that threshold got 30 of 54 calls right, including 13 with a second to spare before the kill. Do not infer that a teammate could have made the trade.

## When two fights could start

For an offline observer, use the absolute three-second hit score to decide when to cut. Use each pair’s share of the total to flag a competing angle. On held maps, choosing 670 calls by that share alone found 292 correct pairs versus 507 by absolute score. A high share can simply mean very little else is happening.

[Backup camera target](development/gapalloccam.csv) keeps the first call per round at a raw score of 50% or higher. If the leading pair accounts for less than half the total, keep a second pair sharing a player when its raw score reaches 20%. In the 671 held-map calls this added 208 alternatives. Correct calls rose from 508 to 526 and false calls fell from 163 to 145. The first exchange was covered 481 times, up from 440. Accuracy per named pair fell from 75.7% to 67.1%. Correct calls with a second of lead fell from 97 to 96. Keep a backup camera ready and avoid announcing both fights as likely.

[Earlier teammate switches](development/gaplaneearly.csv) at the separate 338 projected-lane call times increased correct calls with one to three seconds of lead from 102 to 108 on maps. False calls increased from 108 to 115. The interval on the extra timely calls included zero. Searching multiple margins yielded small, inconsistent tradeoffs.

Example observer wording for a split forecast is “Stay with the defender for this angle. There’s another possible fight on the same camera.” For player review, hide opponent forecasts and ask “Which angle were you covering, and what cue made you turn?” Seek the player’s account before attributing a turn to sound or a call. These are sample prompts, not reconstructed communications. Run gapalloccam16.py and gaplaneearly16.py after the pair and lane studies.

## Whose camera catches the action?

[Choose a player](development/gapallocplayer.csv) at the first 50% pair alert per round. Between the two players, follow the one with the larger share of predicted exchanges against all opponents. On held maps this caught 553 of 671 calls, versus 539 when following the likely shooter. Of the 118 misses, 94 had no firearm damage and 24 had damage elsewhere. On the extra series, coverage rose from 689 to 717 of 901 at the same call times. The heuristic forecast for player involvement averaged 79.6% against 79.6% observed, with 2.46 percentage points of ten-bin calibration error. Median successful lead was just 0.34 seconds. To name the first shooter, the readiness model still did better.

**An Ancient replay at 15 seconds.** In the first held-map example where the highest-share player was outside the top pair, T1 against CT3 scored 73%. T5 had two possible fights, 51% against CT4 and 35% against CT2. T5 accounted for 53% of T-side exchange weight against T1’s 47%. At +0.52 seconds T5 damaged CT4. At +0.59 seconds CT3 damaged T1. The two scores for T5 cannot be added to get a probability of involvement.

For a spectator replay, pause before either hit and ask which camera could catch two engagements. For player review, hide the opponent scores and ask “What were you holding here, and when did you decide to switch?” Neither the predicted interactions nor the replay establishes what a player knew.

[Timing a warning](development/gapalloclead.csv) remains difficult. Of 701 extra-series alerts for three possible pairs, 197 captured the first hit one to three seconds ahead. There were 252 without damage, 208 too early and 44 with a different pair. Median successful lead was 1.70 seconds.

[Following a second kill](development/gapreplycal.csv) offers a different use. Flag the first clock at or above 40% for an opening and a qualifying follow-up. On held maps this captured 166 of 306 calls with 140 false alarms. Of the 166 successes, 73 had a full second before the first kill and 132 before the second. In the extra series 218 of 403 were right, with median leads of 0.58 and 1.60 seconds. A useful observer cue is “Keep the wider view for a possible follow-up.” The next kill can come from another player on either side.

## The second kill

Run [followdesk16.py](followdesk16.py) to generate the local spectator exercise at outputs/chimera16/dueldesk_local/follow.html. It includes all 306 held-map alerts and 403 extra-series alerts from the 40% threshold. Choose a living player and scrub the two seconds before the forecast. Probabilities remain fixed at the cutoff. Use **Reveal play** to compare the order of deaths and first recorded firearm damage. The page is offline and includes hidden opponents. Keep it in spectator review.

[Camera comparison](development/gapreplycam.csv) selects the most likely second killer before the first death and counts a success if that player becomes either participant in the second kill. This caught 92 of 306 calls on maps versus 63 for keeping the primary camera. The gain was 29 calls (95% series interval 14 to 45). There were 57 correct shooters, 35 victims, 74 wrong players and 140 calls without a qualifying second kill. Median successful lead was 1.62 seconds. The same change gained 29 calls on held teams and 20 on extra series. Reversing motion produced similar coverage. A camera hit rate near 30% makes this a backup for review.

**First held-map card, Nuke round 2 at 85 seconds.** The model gives a follow-up 64.6%. Its camera is T5. The T5 trace shows three shots in the last half second, possible sight of CT1 and a CT1 step in range. The first firearm hit between T5 and CT1 arrives at +0.13 seconds. T2 kills CT2 at +0.72 and T5 kills CT1 at +2.17. Useful commentary is “Two fights were underway. T2 got the first kill while T5 was already exchanging damage with CT1.” There is no evidence here that T5 acted because of T2’s kill or heard the step.

For a player review, close the observer display. Ask “What were you aiming at as you fired, and what would have made you change targets?” Keep the player’s own recollection separate from the replay inference.

### Picking a replay angle once a kill is on screen

At the end of the first qualifying kill tick, [refreshing the surviving players](development/gapfreshcam.csv) improved next-killer selection over the [earlier camera](development/gaplivecam.csv) from 298 to 362 of 698 actual replies on held maps and 409 to 497 of 931 in additional series. Those counts condition on knowing a reply occurred. In a replay the operator also needs to decide whether to cut.

On the same 458 held-map opportunities as before, correct calls rose from 133 to 155. Letting the refreshed forecast make its own first call per round at 20% gave 177 correct in 496 attempts. There were 180 without a qualifying reply and 139 with the wrong shooter. Median lead on hits was 0.52 seconds and only 49 hits gave a full second. At 50%, just 52 of 94 were correct despite a 62.7% average forecast. Only two gave a full second.

Use these as spectator replay bookmarks. For a successful cut, rewind and check if the second player was already aiming or firing before the kill feed changed. Describe the order of visible actions. A pre-existing fight can look like a reaction. Keep opponent positions, observer sight lines and inferred sounds out of player advice.

### Give the camera a second to get there

[Pick a shooter whose kill is one to two seconds away](development/gaplatecam.csv). Earlier kills count as misses. At an offline budget of 100 cuts, one per round at most, held-map hits rose from 2 to 16. The earlier camera on the new clocks already got 13. Choosing when to cut explains most of the gain. Of the 100 new calls, 36 came too close to the kill, 34 had no qualifying reply and 14 picked the wrong player in the right time window. Average confidence was 22.9% and coverage was 16 of 324 eligible late kills. A fixed 15% cutoff gave 25 hits in 186 attempts. Use the ranking for replay review.

**G2–MOUZ, Inferno round 16, tick 155734.** CT3 kills T4, leaving T5 at 84 HP against two CTs. The static rays between T5 and CT3 are blocked. T5 moved about 32 units in the preceding quarter-second. Extending that motion alone opens a line at one second. The held-map camera gives T5 a 22% chance of the next kill in the one-to-two-second window. The first recorded firearm damage between them comes 1.56 seconds later. T5 trades CT3 at 1.86 seconds. The fuller round model gives T a 51% chance here, versus 45% if both teams were equally likely to lose the next player. These are estimates at the cut.

A spectator can say “T5 was already moving before T4 fell. The trade came just under two seconds later.” For player review ask “What were you checking as you moved, and what changed when the kill appeared?” Keep enemy locations, potential sight lines and inferred audio out of the prompt.

### Corner watch

Open outputs/chimera16/dueldesk_local/corner.html after running cornerdesk16.py. The two sets of 100 spectator decisions include all the misses. The opening example is selected for illustration. Pick a surviving player and an opponent, scrub the preceding second, then compare stationary and moving projections. Select a 125 ms column to see the selected player's shots, possible sight and opposing steps in range. Reveal the recorded outcome with R.

In the Inferno example above, the bomb has been planted for 23.05 seconds. CT2 carries the remaining kit and nobody is defusing. The separate compact round model moves from 46.4% to 47.3% for T when given those objective features. The 51% figure in the main panel uses a different roster model. The difference between models does not measure the value of the trade.

[Testing the new clock for each pair](development/gapracecam.csv) produced 15 correct held-map calls at a budget of 100. The model forecast 24.4% on average. Eleven hits offered at least one second before that pair's first recorded firearm damage in the sampled window. Keep the previous camera choices for the exercise. For a private review, hide the spectator panel and ask “How much time did you think was left, and what information made you move?” Leave opponent inventory and hidden positions out of the prompt.

### Calling an approaching plant

Use the first forecast of at least 60% per round with a living carrier outside the reported plant zone. [The 20-second plant forecast](development/gapmarchcheck.csv) got 117 of 154 held-map calls right, averaging 76.6% confidence. Median lead on hits was 9.14 seconds. Of 117 hits, 108 gave at least five seconds of notice. There were 37 false alarms. This caught 50% of rounds with an eligible positive window. In additional series 141 of 166 calls were correct, with 8.83 seconds median lead and 40% coverage.

**FaZe–MOUZ, Nuke round 2, tick 15169.** After T2 kills CT2, T5 has the bomb. T2 is about 26 route units from the carrier's nearer site and T5 is about 689 away. Both surviving CTs are over 1,800 route units away. Plant probability rises from 73% using roster and clock to 93% with the forecast of the next fight and site access. The plant follows 7.80 seconds later. A spectator can say “T2 is already at the site. The carrier has room to catch up.”

**FaZe–MOUZ, Ancient round 23, tick 169462.** T3 kills CT1 and the model gives a plant 67% in the resulting 2v2. T3 is near the site and T5 has the bomb, but no plant occurs and CT wins. A lead in distance does not guarantee safe passage. In private review ask “What had you cleared, and how did you plan to cover the plant?” Keep opponent positions and observer-only information out of that discussion.

### Two ways to review a site approach

**After a kill**, run `marchdesk16.py` and open `outputs/chimera16/dueldesk_local/march.html` locally. Plant watch contains 154 held-map calls and 166 additional calls. Start with the Nuke and Ancient examples above. Select a survivor, compare the two site routes, and step back two seconds. Try to describe coverage before revealing the outcome with **R**. The overhead sketch omits walls and vertical separation. These distances and risk estimates belong in spectator review only.

**At regular preplant snapshots**, [the new forecast](development/radaralert.csv) can flag the approach without waiting for a kill. Take the first call per round with a living carrier outside the reported zone. At 60%, 275 of 370 held-map calls were correct, against mean confidence of 76.8%. There were 95 false alarms. Hits had a median 9.92 seconds of lead and 253 gave at least five seconds. This caught 76% of the 361 rounds with an eligible positive window. In the additional series, 390 of 481 calls were correct with 9.66 seconds median lead. Raising the threshold to 75% cut held-map false alarms to 47 and coverage to 65%. The two studies have different eligible rounds.

For commentary, “They’re in position to try a plant” leaves room for the next fight to interrupt it. For player review, ask “Who was covering you, and which cue would have made you wait?” Use only what the player could verify from their own view and communications.

### Three different endings to a likely plant

[Of 95 held-map false alarms](development/radarmiss.csv), 39 ended in an attacking win by elimination, 24 had a later plant and 32 ended in a defending win without planting. Waiting for the carrier to come within 1,200 route units increased precision from 74.3% to 77.6%, while median lead fell from 9.92 to 8.52 seconds. Raising the probability threshold produced similar results at matched volume. Run `radarmiss16.py --examples` for the replay timelines.

- **Vitality–Falcons, Inferno round 1, tick 8583.** Plant forecast 87%. CT2 had two HP and killed the carrier. T2 traded 0.33 seconds later and T5 planted at +8.22. For a spectator, “They lost the carrier, but the trade kept the plant alive.”
- **Same match, round 13, tick 118362.** Plant forecast 81%. CT4 killed T1, then CT1 killed T5 and the carrier before two seconds elapsed. CT won without a plant. For private review ask “Who could trade you as you crossed, and what information did you have before committing?”
- **MOUZ–G2, Vertigo round 10, tick 82044.** Plant forecast 95%. T1 eliminated all three remaining defenders in 1.31 seconds, ending the round before the plant. A missed plant call can still describe a strong attack. Keep the original forecast scored as a miss.

### Reviewing a dropped bomb

Pause at the carrier's death. Check the last facing direction and the space ahead, then ask which teammate could collect while someone else covered. The projected point estimates where a player might regain possession. Keep enemy positions from the spectator replay out of team advice.

- **MOUZ–FaZe, Overpass round 2, tick 13102.** T4 drops C4. Projecting forward raises the chance of pickup within two seconds from 26% to 52%. T2 is the model's first choice and recovers after 0.58 seconds. CT still wins.
- **Vitality–Spirit, Mirage round 8, tick 62876.** The projection raises the forecast from 37% to 68%, with T4 favored. T1 collects 17.81 seconds later. A nearby teammate can be busy with a more urgent fight. Review what the players could see and which routes they had covered.

[At the first 40% call per round](development/recovercheck.csv), only 10 of 21 held-map calls were correct. Eight also named the right receiver. Median lead was 0.14 seconds and only one hit gave over half a second of warning. Use this in slow-motion review. Prefer “T2 collected immediately after the drop” once the pickup is visible.

### Review the handoff in slow motion

When the carrier releases C4 alive, freeze the replay before showing the pickup. Look at the carrier's facing direction and which teammate is already crossing that line. After revealing the next two seconds, check whether the receiver is still carrying five seconds later. A quick transfer alone says little about which side will win.

At the [first named call of at least 80% per round](development/tossaudit.csv), the model spoke in 169 of 511 held-map rounds containing a release. It correctly named 163 receivers (96.4%, series interval 93.9–98.6%, mean forecast 94.3%). Three other teammates collected and three releases had no fast transfer. The named player still held C4 at five seconds in 147 of the 163 hits. Additional series had 232 hits from 243 calls in 649 rounds. Median warning was only 0.19 seconds on maps and 0.17 in additional series. Just four and eight correct calls respectively preceded pickup by more than half a second. Use this to annotate replays. Avoid calling for a live pass based on these results.

For carrier deaths, run recoverdesk16.py after the recovery studies. Open outputs/chimera16/dueldesk_local/recovery.html offline. Use the two featured rounds above, choose a teammate and press R to reveal the result. Try the first-call and miss filters at 40%. The spectator schematic includes both teams and omits walls and floor geometry. A straight line on screen cannot establish what a player saw.

### Pause when the plant completes

Ask which defender is already moving toward the site, who can join and where they could cover each other. At a [40% threshold for two CTs closing together](development/fusepush.csv), 45 of 78 held-map calls were correct, 33 missed and 30 had first crossings within a second of each other. Both CTs had to be at least 250 units closer at the same moment within five seconds. A pair can meet that test while taking separate routes.

For spectator review, [average the compact and detailed five-second casualty models](development/fusecheck.csv). At a 65% CT win threshold the model flagged 47 of 365 held-map plants, caught 42 of 96 wins and made five false calls. It predicted 78% on average for those calls versus 89% observed. Median time until the first defuse attempt on correct calls was 12.9 seconds. In additional series it caught 54 of 138 wins with 13 false calls and 82% forecast versus 81% observed.

- **MOUZ–FaZe, Overpass round 20, tick 173950.** Four defenders faced one attacker. The model gave CT 97%. The last T died 1.63 seconds later. CT3 started defusing after 5.09 seconds and CT won.
- **PARIVISION–Vitality, Inferno round 25, tick 256366.** Three defenders faced one attacker. The model gave CT 93%. The defenders died 5.92, 8.19 and 11.41 seconds later without starting a defuse. Replay the gaps between the fights from each defender's view. Could a teammate have covered the first contact?

Keep opponent locations and model odds in spectator commentary. In a player review, ask what the player could see or hear before moving. A logged step near a defuse and a turn toward C4 do not establish what prompted the turn.

### Replay a retake and check the call

Run fusedesk16.py after the plant studies and open outputs/chimera16/dueldesk_local/retake.html offline. The desk covers 897 plants. Select a player, press **R** to reveal the timeline and **Space** to play or pause. The chapter buttons jump to kills and defuse attempts. Poses interpolate between samples on a schematic map. The original plant odds stay visible. The update strip adds the latest available estimate as playback passes each observation. Choose **New calls** or **New misses** to find forecasts that crossed the threshold before the first defuse attempt. Jump to the call and rewind to compare the two rosters.

At the [first update reaching 65%](development/fusealarm.csv) before a defuse attempt in rounds originally below 65%, the model made 35 calls in 305 eligible held-map rounds. CT won 28, with seven false alarms. The mean prediction was 79% versus 80% observed. Median lead to the first defuse flag among correct calls was 6.54 seconds. In additional series there were 50 hits and 13 misses in 455 eligible rounds, with 9.09 seconds of median lead. The roster had already changed in 30 of 35 and 59 of 63 calls respectively.

- **NAVI–FaZe, Mirage round 30.** Find plant tick 222882. At +5 seconds a four-against-two T advantage had become one T against two CTs. CT odds rose from 4% to 81%. The first defuse began at +11.34 seconds and CT won.
- **Vitality–MOUZ, Nuke round 12.** Find plant tick 100751. At +15 seconds the same one-against-two situation raised CT odds from 19% to 73%. No CT started defusing and T won. Review the approaches from each defender's view. When one turned toward the bomb, could the other still cover the route?

Keep these odds in spectator review. For a player, start with their own view, teammates' positions and the time remaining. Check the replay before attributing a turn to a specific sound.

### Recognizing a possible save

In **PARIVISION–MOUZ, Dust2 round 18**, find plant tick 157136 and advance ten seconds. Both remaining defenders had moved over 200 units farther from the planted position with no HP change. CTs fired again, neither started defusing, and both survived. The next round began with both above 2,000 in equipment value.

An accurate spectator line at the ten-second mark is “Both defenders have pulled away from the site. Watch whether they protect their guns or turn back.” Hold off on declaring a save until their later movements confirm it. In a team review, check the remaining time, kits, available cover and the route back from each defender's viewpoint. A possible save can still involve another fight.

### Compare two Dust2 exits

In the Retake desk select **Dust2 · R18** or **Dust2 · R22**. Press **R**, then jump to the withdrawal. Pause before revealing **Round end** and **Next opening**. Decide which player could cover the other on the way out. The first CT shot button appears once the replay has reached that shot.

- **PARIVISION–MOUZ, round 18.** CT1 fired at +29.30 seconds. Both withdrawing CTs survived. Their next opening equipment values were 5,950 and 6,400.
- **NAVI–Spirit, round 22.** CT1 and CT2 had both pulled away by +3 seconds. CT1 still fired at +19.69 seconds. Both died and each started the next round with equipment worth 200.

For player review, pause at the first turn away from site. Check teammate spacing, the exits already covered and the last cues the player could reasonably have noticed. Use the opposing view afterward to check whether the attacker was already guarding an exit. A fight on the way out does not establish a chase.

## Following a flash

Pause at detonation, then advance 16 and 32 ticks. For the player's review use their own view. Ask which piece of cover they chose, whether they had their gun ready and when they could turn back to support a teammate. Ask about a call or sound only if the replay actually provides it. Keep hidden positions and predicted targets in the separate spectator pass.

**Spectator replay.** Numbers here are one-based within each side in freeze ID order. These examples use [recorded damage](development/popfire.csv) and [estimated sightlines](development/popguide.csv).

- **Vitality–Spirit, Nuke round 21, tick 182198.** CT4's flash caught T1 and T3 close together. T3 turned away before the pop. The demo reported 0.97 seconds for T3 and 4.89 for T1. Both faced back within half a second. CT5 hit T1 at +40 ticks, T3 hit CT5 at +44, CT5 killed T1 at +53 and T3 traded at +57. Pause before the trade. Which player was able to help?
- **Vitality–Spirit, Nuke round 1, tick 7839.** T5's line opened at +0.25 seconds and closed by +0.5. T2 killed CT3 at +1.0. The brief opening and the conversion involved different players.
- **FURIA–Vitality, Inferno round 9, tick 67864.** The held-map model gave CT1 a 69% chance of following CT2's flash. CT3 landed the qualifying hit at +91 ticks. Check the other teammates before naming the likely responder.

[One camera call per round](development/popcall.csv) at a 25% threshold gave 47 correct and 57 false calls in 604 eligible rounds on held maps. In 33 correct calls the impact was at least half a second away, and 29 gave that much warning before the chosen player's next recorded shot. Additional series gave 57 correct and 85 false calls in 803 rounds, with 34 and 24 meeting those lead times. Raising the threshold to 50% produced 26 correct of 56 in additional series despite a mean forecast of 66%. Use this to find clips. Avoid presenting the probabilities as dependable live advice.

### Flash review desk

Run popfollow16.py again to save the updated forecasts, then popreview16.py. Open [the local flash viewer](../../outputs/chimera16/dueldesk_local/flash.html). The 3,039 clips include the three examples above. Choose a player at detonation, advance 32 ticks, then reveal the first hit and the rest of the firearm sequence. Damage numbers are raw demo reports and can include overkill. The map stops at +0.5 seconds. Use the event list for later ticks.

[At a 25% player cutoff](development/popreview.csv), the half-second update gave 48 correct in 84 calls on held maps and 47 in 94 calls in additional series. Only 11 and 13 respectively left at least half a second before impact. The updated scores have a shorter remaining window and exclude early fights. On Nuke round 21 the model picked CT5 twice. The second call left only eight ticks. For a commentary exercise, make the pick at the pause and explain the trade after the reveal.

## After the opening kill

Pause half a second after the first death, with nine alive. Ask whether the lead will grow, hold or shrink by the five-second mark. In [held-map development](development/exactflat.csv), a score of at least 50% for growth or shrinkage triggered 77 calls in 657 rounds. Of those, 44 were right, 22 kept the original margin and 11 moved the opposite way. Additional series gave 85 right from 130 calls in 916 rounds. Average scores were about 61% in both pools.

**Spectator review · Vitality–MOUZ on Nuke.** Use the demo ticks below as the opening kill. Advance 32 ticks to see the forecast state. Slots are numbered from one within each team.

- **Round 15, tick 136104.** The forecast gave CT an 89% chance of extending the lead. CT4 opened and CT1 followed against T1 at +68 ticks. The CT margin grew by three more players and CT won.
- **Round 18, tick 158003.** CT5 opened and killed T1 at +37 ticks. The model gave CT a 66% chance of extending the lead at five seconds. The margin returned to one and CT lost the round. Stop after the double and look for the next trade.

The [named trade forecast](development/exacttrade.csv) at or above 20% at +32 ticks was correct on 31/73 held-map calls and 40/108 additional calls. No correct held-map call and only three additional calls left half a second before the helper’s first recorded shot since the opening. Use the pause for review.

**Player review.** Start with the player's recording alone. Where was their crosshair before the first kill? When did the next teammate come into supporting range? Check what they could see and whether a call or footsteps are actually audible. Switch to spectator positions only afterward.

### Opening review desk

Run exactdesk16.py after the [site and sequence studies](REPLAY_FINDINGS.md#where-are-the-other-players-when-the-opener-falls). Open [the local viewer](../../outputs/chimera16/dueldesk_local/opening.html). The 1,573 clips all have nine survivors at +32 ticks. **At kill** rewinds the same clips for context. All forecasts use the half-second mark. Use **Fit all players** and compare the projected pressure at the opening CT's nearer site with the other site. The weights summarize proximity, health, equipment and movement. They are neither headcounts nor evidence of a called strategy.

**Two Inferno rounds show why it helps to pause.** Both examples are from round 7. Use the spectator view only after reviewing the player's own recording.

- **Vitality–NAVI, tick 70070.** The opening CT's nearer site had estimated T/CT pressure of 0.16/1.62. Across the map it was 3.17/0.47. The combined forecast gave T 93.3% versus 62.3% using the opening state. T kept the lead over five seconds and won.
- **FURIA–Vitality, tick 53685.** Estimated pressure of 3.50/0.71 supported a 93.7% T forecast. CT4 killed three attackers at +1.67, +3.13 and +4.91 seconds. CT won. Review the spacing between those fights and check when the next attacker could actually help.

At a 75% threshold the [win-call filter](development/exactdesk.csv) selected 592 rounds. The opening side won 496 and lost 96. Mean score was 83.7%, observed frequency 83.8%. This single threshold cannot establish calibration throughout the range. Use **Missed calls** to examine every exception.

### Two-site review

Open the [local spectator desk](../../outputs/chimera16/dueldesk_local/pressure.html) after pressdesk16.py. Review the player's own recording first. When was the last reliable teammate call? Which angle could they cover as they moved? Check the actual audio before attributing a turn to a footstep.

Then compare the two sites. **Rewind** using the position selector. Only distances change. The roster, focus site, HP, C4 and recent emissions stay fixed at cutoff. A ray indicates possible sight. A step or shot marks an emission. These cannot establish what a player noticed.

- **G2 vs Vitality, Anubis round 2, 75 seconds.** The right site showed T/CT pressure of 4.12/0.16 against 0.15/1.55 on the left. T win odds rose from 49.2% to 71.8%. The plant followed 4.3 seconds later and T won.
- **MOUZ vs Vitality, Nuke round 9, 85 seconds.** Select **Misses**. Upper and lower T weights were close at 0.87 and 0.75. T fell from 42.8% to 30.1% but planted 22.7 seconds later and won. Compare both floors before calling the intended finish.

[The first five-point change](development/pressdesk.csv) flagged 234/774 rounds. The side whose estimate rose won 143 and lost 91, compared with a mean forecast of 56.4%. It could still be the underdog. Median time to round end was 38.2 seconds.

[The separate plant alert](development/pressplant.csv) required at least 60% for one site within 20 seconds and no carrier reported in a plant zone. The first alert per round hit 271/382 times with 9.5 seconds median lead on hits. Mean forecast was 78.2%, observed 70.9%. All 111 misses were timing or occurrence errors. There were 22 later plants, 39 T wins without planting and 50 CT wins without planting. A useful commentary question is whether the attack has time to finish the plant.

### C4 clock warnings

In the [local clock desk](../../outputs/chimera16/dueldesk_local/clock.html), compare the recovery, travel and plant segments with the dashed deadline. Varying [assumed pace](development/leandesk.csv) changes the travel estimate for the same situations. Watch the player's recording first and check when the team last confirmed bomb control.

[The first warning](development/leanwarn.csv) flagged 140/1,811 development rounds. CT won 138, compared with a mean forecast of 97.2%. Median lead to round end was 10 seconds, with at least five seconds in 116 cases. The warning covered 95 of 103 CT wins without a plant ending exactly at 115 seconds. That timestamp is a proxy for a timeout. Two rounds still had a plant. A travel estimate alone cannot establish that saving was the best choice.

Select **Exceptions** for three distinct cases.

- **MOUZ vs Spirit, Nuke round 6.** Ten seconds remained. The route estimate plus plant allowance was 13.1 seconds. T planted in 8.2 seconds and CT won.
- **PARIVISION vs Vitality, Mirage round 18.** With 35 seconds left, the estimated recovery and site route exceeded 7,690 units. T planted after 29.5 seconds and won. Check how far the pickup occurred from the release position.
- **Falcons vs MOUZ, Dust2 round 16.** The clock warning came with 20 seconds left. T won 9.2 seconds later without planting. Review the fights still available before interpreting the clock.

### Five-second approaches

Use the [offline spectator viewer](../../outputs/chimera16/dueldesk_local/approach.html) to compare facing with route progress for all ten slots. The angle is relative to a possible route waypoint. A player can cover a different angle while moving. Check the player's recording first for a visible threat or audible call and only then compare spectator positions.

[First calls at 50%](development/commitcall.csv) selected 774 of 1,811 rounds for two or more attackers. There were 470 hits and 304 misses. The mean forecast was 65.3% against 60.7% observed. At least two attackers already gained over 62.5 units toward the site in the preceding second in 760 calls. For defenders, 1,192 of 1,786 calls qualified, close to the mean forecast of 66.8%. Describe these as forecasts of continued movement. The five-second horizon measures when we score movement, not how far in advance we know it will start.

- **G2 vs Vitality, Anubis round 13, ten seconds after freeze.** The model gave 98.8% for a group approach to the right site. T3, T4 and T5 advanced along with CT3. T won.
- **FaZe vs MOUZ, Nuke round 2, 45 seconds.** Select **Show misses only**. Despite a 96.3% group estimate toward lower, only T3 qualified. CT1, CT2 and CT5 advanced. T won anyway. Review the floor changes before interpreting an apparent lack of support.

### First steps

Open the [local spectator drill](../../outputs/chimera16/dueldesk_local/start.html). Pause before reveal. Compare the chance of a large displacement with the chance of heading to the selected site. Check the player's own view for a reason to leave cover. Spectator estimates cannot tell you what the player heard or knew.

[First calls at 50%](development/stagecall.csv) selected 766 of 1,798 eligible T rounds and 503 of 1,801 CT rounds. Attackers had 437 hits and 329 misses, 57.0% observed versus 60.0% forecast. Defenders had 281 hits and 222 misses, 55.9% versus 61.6%. Among hits the first sampled displacement of 100 units came a median 1.5 seconds later for T and 1.0 for CT. Most misses stayed below 300 throughout. [At the same clocks](development/stagemiss.csv) without equipment, the model picked 427 and 278 correct players. Across all 9,763 clocks with multiple slow attackers, equipment identified 100 more movers, a gain of 1.02 percentage points [.71, 1.42] by event.

- **Falcons vs MOUZ, Mirage round 22, 35 seconds.** T5 switched to a knife as utility inventory fell. The estimate rose from 61% without equipment to 90% with it. T5 displaced 905 units toward the left site and CT won.
- **Spirit vs Vitality, Nuke round 21, 80 seconds.** Select **Show misses only**. T4 switched to a knife and reached 399 units from the start at two seconds. At five seconds T4 was only 276 units away. The 82% call missed even though the player moved. T won.
- **FaZe vs MOUZ, Overpass round 23, 95 seconds.** CT3 moved 942 units without qualifying for the left site. Review the route before calling this a rotation.

### Paired starts

Open the [local paired replay drill](../../outputs/chimera16/dueldesk_local/paired.html). Before revealing the outcome, separate three questions. Will both highlighted players move soon? Will anyone approach the pressured site? Which angles might change as a result? The estimates use spectator information. Check the player's own view and comms before offering advice.

[First pair calls at 25%](development/startcall.csv) selected 737 of 1,699 eligible T rounds. Both started on 278 calls, with 459 misses and a 35.4% mean prediction versus 37.7% observed. Among hits the second player reached 100 units at a median 1.5 seconds. Only 24 hits also saw both players qualify for the site. CT calls were overconfident, with 99 hits and 274 misses at 35.0% forecast versus 26.5% observed.

- **B8 vs MIBR, Ancient round 9, 45 seconds after freeze.** T3 and T4 were 196 units apart. Both crossed 100 units within half a second. Only CT1 qualified for the right site. T won.
- **Monte vs paiN, Dust2 round 3, 20 seconds.** Choose **Show misses only**. T1 and T4 missed the two-second cutoff despite 82% pair odds. Adding route options cut the T group estimate for the left site from 55% to 26%. CT2, CT3 and CT4 approached and CT won.

At a 50% group threshold the new route model caught 565 of 870 T calls, versus 479 of 775 previously. Two players were already advancing in 834 of the new calls. Restricting selection to earlier clocks yielded 50 hits in 95 calls at a mean 64.3% prediction. Avoid declaring a planned execute.

### First firearm hit

In the [spectator matchup viewer](../../outputs/chimera16/dueldesk_local/matchup.html), compare the pair's chances with and without a lateral check. Read each direction separately. A likely fight can still be a toss-up between shooters. Use **Quiet and blocked** to review an encounter before any sampled clear line, with no living player's gun discharge in the latest half second. Check what each player actually saw or heard on their own recording. Keep opponent positions and model odds in spectator review.

[First calls at 25%](development/edgecall.csv) covered 1,677 of 1,811 rounds. The pair was right 899 times against a 51.9% mean forecast, and the direction was also right 622 times. There were 357 other pairs and 421 intervals without a hit. Median lead on correct pairs was 0.45 seconds. Only 198 correct calls gave at least a second.

The quiet and blocked filter selected 943 of 1,808 eligible rounds. It had 421 correct pairs, 44.6% observed against 44.4% forecast. Of the 522 misses, 351 had no firearm hit and 171 had a different pair. Median lead on correct pairs rose to 0.92 seconds. There were 188 correct calls at least one second early and 50 at least two seconds early.

- **FURIA vs Vitality, Inferno round 12, 105 seconds after freeze.** Both lateral projections opened a line. Continuing current movement gave neither one. CT2 hit T3 after 1.31 seconds. CT won.
- **FaZe vs MOUZ, Nuke round 5, 95 seconds.** With the filter on, choose **Show wrong pairs only**. The model gave T4 and CT4 a 91.4% chance of the first hit. No firearm damage occurred in the interval. T won.
- **FURIA vs Vitality, Overpass round 7, 50 seconds.** The model gave the pair 99% and favored CT4 as shooter. T1 hit CT4 two ticks later. This was already an active fight and offered little useful warning.

### Who survives?

Open the [exchange viewer](../../outputs/chimera16/dueldesk_local/exchange.html) and select **Picks differ**. The first column of probabilities asks who takes the first hit. The second asks who dies while the other member of that pair survives. A shooter can be the sole loss. Inspect the player's own recording for a possible retreat, a teammate in support and whether they had a reason to expect a reply. Spectator odds and unseen enemy locations belong only in replay analysis.

[At the first 20% call](development/costcall.csv), the model named the sole loss in 580 of 1,587 calls across 1,811 rounds, with 1,007 misses. The average estimate was 35.0% versus 36.5% observed. These counts credit any correct name in a first-tick tie. [Splitting credit across ties](development/costnamed.csv) gave 578 against 552.5 for picking the most likely first target at the same clocks. When the two picks differed at the first qualifying disagreement, the survival model got 145 of 477 right and the first-target pick got 98. Median lead among these successful survival calls was 0.45 seconds.

- **MOUZ vs The MongolZ, Ancient round 3, 45 seconds after freeze.** In **Picks differ**, advance to the second case. CT4 was most likely to take the first hit. The model put T2 at greatest risk of being the only loss. CT4 hit T2 after 0.44 seconds and only T2 died. CT won.
- **FUT vs Vitality, Mirage round 6, 35 seconds.** The highest disagreement call gave T4 a 56.2% chance of being the sole loss. T4 hit CT5 after 0.06 seconds and both died. CT won.

[Choosing an earlier warning](development/costlead.csv) changes which fight gets reviewed. With a target budget of half the rounds, the delayed model correctly named 220 pairs at least one second early in 886 calls, versus 63 of 895 urgency calls. Using the urgency model's picks on the delayed clocks gave 219 timely calls. The timing policy mattered far more than the change in names. Restricting the test to before the round's first firearm damage narrowed the difference to 132 of 846 against 114 of 851.

### Two fights in five seconds

Open the [two-fight spectator viewer](../../outputs/chimera16/dueldesk_local/twolanes.html). Before revealing the kills, compare the two highlighted pairs. Check each player's own recording for any reason to turn, hold or move. The lines join predicted pairs through any intervening walls. Keep opponent positions, estimated angles and win odds in spectator review. A useful question for the player is “Which teammate could still cover your next step, and what information did you have when you moved?”

[First 20% calls](development/cascadecall.csv) covered 913 of 1,811 rounds. The first two opposing firearm kills involved four different players 354 times, 38.8% observed against 39.5% forecast. Naming both pairs succeeded 145 times with 768 misses, 15.9% observed against 17.0% forecast. Only 51 correct calls came a second before the first kill. Median lead was 0.70 seconds to the first kill and 1.98 to the second. Where the two ranking methods disagreed, the new ranking got 9/162 right against 17 for the first-hit ranking. Among 133 calls giving the exact pairs at least 30%, only 33.1% succeeded against a mean estimate of 42.7%.

- **MOUZ vs Spirit, Mirage round 18, 75 seconds after freeze.** The first card assigned 73.7% to both pairs. Both lines had smoke flags. T3 killed CT2 after 0.09 seconds and the second gun kill never came in the window. T won.
- **FaZe vs MOUZ, Nuke round 5, 15 seconds.** The third card named both pairs correctly. CT5 killed T2 after 0.05 seconds and T1 killed CT3 after 0.34. CT won. This makes a useful replay pause, with little time for advice.

[After the first kill](development/cascadesound.csv), a separate movement forecast correctly named the next teammate to exchange damage with the killer on 249 of 451 calls at 20%. Only 68 gave half a second of lead and 20 gave a full second. Inspect whether the teammate was already moving toward an opening when the kill happened.

### Two kills for one side

In the [spectator viewer](../../outputs/chimera16/dueldesk_local/volley.html), call the side before naming individuals. Check the player's own recording for when support became available. Keep the opponent positions and spectator forecasts out of player advice.

[At the first 20% call](development/volleycall.csv), 226 of 714 calls in 1,811 rounds got the side right, with 488 misses. Forecast 29.0%, observed 31.7%. Only 54 named both kills in order and 80 correct side calls came at least one second early. The early drill at 10% got 115 of 792 right with a full second of lead, 14.5% against 14.7% predicted.

- **MOUZ vs Spirit, Dust2 round 15, 85 seconds.** CT3 killed T4 and then T3. The top forecast had CT4 making the second kill. The side was right.
- **Falcons vs Spirit, Mirage round 5, 30 seconds.** The first early card got both CT5 kills right but missed the required lead by one tick. The first kill came at 63/64 seconds.

### First shot or first kill?

Open the [duel viewer](../../outputs/chimera16/dueldesk_local/reticle.html) and select **Picks differ**. Compare the first shot, first damage and kill forecasts. For player review, check whether the weapon was ready and where the player was aiming when the target became visible. Keep hidden positions and spectator odds out of player advice.

[First 30% pair calls](development/reticlecall.csv) covered 1,629 of 1,811 rounds. The model named both players in the right direction 589 times against 568 previously. That leaves 1,040 misses. Mean forecast was 37.2% versus 36.2% observed. Only 217 correct calls came a second early. On the 800 disagreement calls, the estimate was 34.7% against 29.5% observed.

- **Falcons vs Vitality, Inferno round 7, 45 seconds.** The first disagreement card favored T2 to fire first and CT2 to win the duel. T2 fired after 0.05 seconds. CT2 dealt damage at 0.17 and killed T2 at 0.56.
- **FUT vs Vitality, Mirage round 4, 35 seconds.** The second unfiltered card favored T4 against a 17 HP opponent. T4 fired first, but CT4 landed the killing shot after 0.06 seconds. The timing leaves little room for a warning.

### How early is the call?

In the [timing viewer](../../outputs/chimera16/dueldesk_local/trigger.html), select **One to five seconds**. Before revealing the result, decide whether the fight is already too far underway to call it early. The bars separate opposite directions of the same duel. A different first gun kill invalidates the call.

[First calls per round](development/triggercall.csv) illustrate the difference between useful timing and recognizing a fight in progress.

| Spectator forecast | Rounds covered | Correct | Misses | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Within five seconds, 20% threshold | 1,645 / 1,811 | 621 | 1,024 | 39.7% | 37.8% | 0.69s |
| One to five seconds, 10% threshold | 1,688 / 1,811 | 261 | 1,427 | 17.7% | 15.5% | 1.88s |

Only 226 of the 621 correct unrestricted calls had a full second of lead. With the one-second requirement, 149 misses named the right killer and victim but the kill came too soon, and 596 saw no opposing gun kill. At those same pauses, picking the pooled model's favorite would have scored 273 hits. Use the timing estimates to discuss uncertainty.

- **Astralis vs The MongolZ, Ancient round 8, 40 seconds.** The fourth one-to-five card gave CT3 a 45.5% chance to kill T3 in that window. The kill came 4.47 seconds later.
- **PARIVISION vs The MongolZ, Dust2 round 15, 90 seconds.** The first card gave CT3 a 61.1% chance against T5 in that window. The kill came after 0.875 seconds, eight ticks short of the required lead.
- **G2 vs Vitality, Dust2 round 10, 60 seconds.** The first unrestricted miss gave CT1 a 95.1% chance to kill T5. T5 killed CT1 after 0.375 seconds. CT still won the round.

For player review, replay the player's own view with audio. Mark the first cue they could verify, when they committed to the angle and whether a teammate could respond. Keep hidden positions and spectator probabilities out of player advice.

### Trade or repeat?

In the [spectator viewer](../../outputs/chimera16/dueldesk_local/reply.html), call the pattern first. Then pick the likely helper and compare the odds of that exact sequence. The round estimate uses the earlier pressure forecast with the updated follow-up model. The pattern uses the newer five-second forecast. Only the first two opposing gun kills count.

[At the first 15% forecast per pattern per round](development/replycall.csv), there were 1,811 eligible rounds.

| Pattern | Correct / calls | Misses | Mean forecast | Observed | Both kills named | Correct ≥1s before first kill |
|---|---:|---:|---:|---:|---:|---:|
| Trade | 228 / 1,024 | 796 | 23.6% | 22.3% | 110 | 80 |
| Repeat | 94 / 454 | 360 | 22.4% | 20.7% | 43 | 35 |

- **Aurora vs The MongolZ, Dust2 round 5, 95 seconds.** CT1 killed T4 after two ticks. T2 traded CT1 at +1.234 seconds. The first trade card called the pattern but expected T1 to answer.
- **Spirit vs Vitality, Nuke round 7, 85 seconds.** The first repeat card favored CT2 killing T1 and then T5. T5 killed CT2 five ticks after T1 fell.
- **Aurora vs The MongolZ, Inferno round 17, 50 seconds.** The second repeat card called both CT2 kills correctly. The CTs won despite a 74% T win forecast.

[Starting at an observed death](development/replyturn.csv) gives a different drill. At 40%, 222 of 405 named trade calls were correct with 183 misses. Forecast 58.9%, observed 54.8%. Just 86 hits left half a second and 28 left a full second. Review the helper's own recording for the first cue they could verify, their angle and whether they had already committed. Keep unseen positions and spectator odds out of player advice.

### Will the carrier get through?

In the [C4 viewer](../../outputs/chimera16/dueldesk_local/breach.html), select **Over 600 units away**. Pause before the reveal and separate two possibilities. Can the carrier reach the site with no nearby defender? Will the team actually plant by then?

[The first 60% call](development/breachcall.csv) covered 920 of 1,811 rounds. It was right 757 times and missed 163 times. Of the hits, 342 were plants by five seconds and 415 were open approaches at the five-second mark. Mean forecast was 80.5% versus 82.3% observed. The distant drill uses 35% and covered 467 of 1,792 eligible rounds. It scored 282 hits and 185 misses, with 57.2% predicted and 60.4% observed. Only four of those calls had a plant within five seconds. In 331 cases the plant came five to fifteen seconds after the call.

- **Falcons vs PARIVISION, Mirage round 1, 55 seconds.** T3 was 1,179 route units away. The first distant card gave open access 93% and an immediate plant 3%. The carrier got through and the plant came at +8.58 seconds.
- **G2 vs MOUZ, Inferno round 8, 100 seconds.** The first unrestricted miss had T1 only 36 units away. A defender was still nearby at five seconds. The plant came five ticks after the deadline.

[For a different pause](development/breachturn.csv), look for a recent defender death near a site with the carrier outside the zone and at least 400 route units away. In this selected subset, 81 of 91 first 60% alerts predicted a plant at that site within fifteen seconds, with 76 correct at least five seconds early. Ten were false alarms. The mean estimate was only 77.2% against 89.0% observed. The rule spoke in 91 of 388 eligible rounds.

Keep these forecasts in spectator review. On the player's recording, identify the first visible or audible cue, when cover became available and whether the crossing had already begun. Avoid disclosing unseen defenders.

### Plant or finish?

Open [the 15-second review](../../outputs/chimera16/dueldesk_local/passage.html). Choose a plant or a finish without a plant. Before revealing the answer, predict the event and separately predict who wins. A plant counts even if a defuse follows quickly. Each list takes the first 50% call per round and ranks by confidence. The lists can overlap.

| [First call](development/passagecall.csv) | Calls | Hits | Misses | Forecast | Observed | Median lead on hits | Hits at least 5s early |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plant, carrier over 600 route units away | 520 | 371 | 149 | 70.0% | 71.3% | 10.05s | 367 |
| Finish without plant, over 15s left | 621 | 437 | 184 | 66.5% | 70.4% | 4.00s | 186 |

The plant calls caught 371 of 702 eligible positive rounds and finish calls caught 437 of 791. For a longer warning on finishes, lowering the cutoff to 35% caught 269 at least five seconds early but raised false alarms to 378 in 851 calls.

- **Falcons vs PARIVISION, Mirage round 1, 55 seconds.** T3 still had 1,179 route units to travel. The five-second estimate gave a 96% chance of an open approach or plant. The 15-second model gave a 99% chance of planting. The plant came at +8.58 seconds.
- **Spirit vs Vitality, Mirage round 8, 70 seconds.** Select misses on the plant list. With five Ts against two CTs, the model gave the plant 97% and a T win 98%. There was no plant and CT won 33 seconds later.
- **PARIVISION vs Spirit, Ancient round 5, 95 seconds.** The first finish miss called a CT finish without a plant at 95%. A plant came at +9.03 seconds. CT still won.

Use the odds and positions for offline spectator review only. On a player's own recording, mark when they first saw a lane open, heard a cue or received a call. Was the move already in progress? Check whether a teammate could cover the crossing using only information available to that player. Demo cues cannot establish what they heard.

### Will anyone try to defuse?

Open the [preplant spectator drill](../../outputs/chimera16/dueldesk_local/anchor.html). Call a plant within 15 seconds and predict whether a CT will ever begin defusing. Even a brief tap counts. The ten slots show death risk **given a timely plant**. A last survivor has zero risk under that condition in these data. No attempt can reflect elimination, withdrawal or a lost race against time.

[First calls per round](development/anchorcall.csv) at 50% for a plant without an attempt caught 500 of 614 positive rounds with 241 false alarms. Forecast 67.7%, observed 67.5%, median plant lead 7.75 seconds. At 25% for a plant with an attempt the model caught 198 of 283 with 343 false alarms. Forecast 37.1%, observed 36.6%, median lead 6.34 seconds to plant and 25.45 to first attempt. Raising the latter cutoff to 60% gave 65 hits and 25 misses.

- **Magic vs MOUZ, Mirage round 4, 55 seconds.** One T faced four CTs. The model put the plant and subsequent attempt at 80%. The plant came at +2 seconds and the first attempt at +20.63. CT won.
- **Natus Vincere vs Vitality, Dust2 round 20, 60 seconds.** The first miss on that list gave the same sequence 71%. The plant came at +4.11 seconds. No CT attempted a defuse and T won.

For player review, rewind to the first teammate withdrawal visible on the player's radar or communicated by the team. Did their own motion change before the shot, after it or only after a teammate moved? Use their recording and communications. Keep opponent forecasts on the spectator screen.

### Breaking a tie or erasing a deficit

Open [the numbers drill](../../outputs/chimera16/dueldesk_local/tandem.html). First name who looks exposed, then predict which side will have more players at the plant or in 15 seconds. If the round ends without a plant first, credit the winner. Compare the checkpoint with the final round result.

[First forecasts](development/tandemcall.csv) from equal numbers at 45% covered 763 of 1,787 eligible rounds. Of those, 423 were correct and 340 missed, including one missing checkpoint. Mean forecast was 54.6% versus 55.4% observed. On 421 hits with a death the first death came a median 1.81 seconds later. Only 88 gave at least five seconds. From one down, the 35% call to recover to at least even reached 418 of 1,488 rounds. It hit 173 times and missed 245 times, with 44.2% predicted and 41.4% observed.

- **FURIA vs The MongolZ, Dust2 round 3, 30 seconds.** From 5v5 the CT lead forecast was 85%. T5 had the highest estimated five-second gun risk. T1 fell first at +3.64 seconds. CT led 4v2 at the checkpoint and won.
- **FUT vs Vitality, Mirage round 4, 35 seconds.** From 4v5 the model gave T a 71% chance to recover. T4 fell almost immediately. It was 2v2 at 15 seconds and CT won the round.
- **MOUZ vs FaZe, Ancient round 13, first contested defuse.** The CT released after nine ticks. A sampled line opened at +20 ticks and damage arrived at +50. Describe the fight after the tap. Check the attacker's own recording for the first cue before attributing the swing to sound.

Use opponent risks only in spectator review. In player feedback, ask when a teammate could cover the cross and whether that movement had already started.

### Which teammates are at risk?

In the [roster drill](../../outputs/chimera16/dueldesk_local/roster.html), predict which single player or pair will be lost by the plant or at the live 15-second sample. If the round finishes without a plant first, the call misses. A pair hit requires both named losses. Other deaths can occur too.

[The first 40% individual call](development/rostercall.csv) reached 1,588 of 1,811 rounds with 875 hits and 713 misses. The forecast averaged 57.1% versus 55.1% observed. Median warning was 2.42 seconds on hits, with 388 at least three seconds early. The first 15% pair call reached 1,554 rounds. It hit 398 times and missed 1,156, with 26.8% predicted and 25.6% observed. Median lead to the first named death was 2.48 seconds on hits. The 50% pair cutoff overestimated risk at 57.6% versus 45.7% observed.

- **B8 vs MIBR, Ancient round 3, 30 seconds.** CT1 and CT5 had a 71% joint forecast. T1 fell first. CT5 followed at +2.44 seconds and CT1 at +11.81. Both were gone at the checkpoint.
- **Falcons vs FURIA, Mirage round 17, 75 seconds.** The highest pair forecast gave CT3 and CT5 an 82% chance of both falling. CT3 died at +0.89 seconds. CT2 fell later and CT5 survived. The team loss count alone would miss this error.

Keep these names and opponent risks in spectator review. From the player's recording, mark the first hit, when they reached cover and when a teammate could return fire. A disappearing sightline might reflect the shooter turning. Avoid inferring awareness or attributing survival to a single movement.

### The second hit

Open [the second-hit drill](../../outputs/chimera16/dueldesk_local/refuge.html). Pause half a second after a fresh injury. Predict whether the shooter lands another hit within two seconds. Then try the return-hit list. A play can satisfy both. Compare the actual line with the two frozen-player tests before describing a retreat.

[First forecasts of at least 50%](development/refugecall.csv) covered 755 of 1,429 eligible rounds for the same shooter. Of these 476 hit and 279 missed, with 62.3% predicted and 63.0% observed. Median lead was 125 ms on hits. Just 60 gave half a second. Return-hit calls reached 459 rounds with 303 correct and 156 misses. They underestimated the hit rate (60.3% predicted vs 66.0% observed). Only 24 were correct half a second early. Use both lists for replay pauses.

- **MOUZ vs The MongolZ, Ancient round 2, tick 16384.** T1 had 13 HP. All four rays were open. The 86% CT2 repeat forecast hit, but T1 returned damage three ticks after the pause, six ticks before CT2 hit again. CT won.
- **Falcons vs Natus Vincere, Inferno round 14, tick 127877.** T5 also had 13 HP and all four rays were open. At 87%, the highest repeat call missed. Neither player damaged the other during the window. CT won.
- **Aurora vs FURIA, Inferno round 16, tick 142808.** CT5 had an 84% return forecast. T5 hit again ten ticks later. CT5 never returned damage to T5 in the window, yet CT won.

Keep these forecasts on the spectator screen. For player review use the player's own recording. Mark when the damage indicator appeared, when movement began and what cover or teammate support the player could verify. Ask whether their movement was already underway. Avoid attributing the turn to a footstep without the player's audio.

### Two fights at once

In [the two-fight drill](../../outputs/chimera16/dueldesk_local/ripple.html), pause on a nonfatal injury. First call the one-second outcome for the two people in the duel. Then look elsewhere. Will a different pair produce a gun kill within three seconds? Compare both guesses with the injured side's chance to win. A kill involving the original shooter or victim cannot count toward the second call.

[First calls per round](development/ripplecall.csv) at 65% for the victim alone falling reached 1,259 of 1,784 rounds. Of these, 970 hit and 289 missed. The model estimated 76.2% versus 77.0% observed. Median lead to death was only .20 seconds on hits. The 75% other-fight rule reached 404 of 1,782 eligible rounds, with 331 hits and 73 misses. It overestimated the hit rate at 86.3% versus 81.9% observed. Median lead on hits was .64 seconds and 118 were at least a second early.

- **MOUZ vs Spirit, Dust2 round 1, tick 11562.** CT5 wounded T4. Both survived the next second. The other-fight call was 99.7%. CT2 killed T3 half a second later. CT won.
- **Monte vs paiN, Dust2 round 18, tick 164890.** T1 hit CT5. The other-fight forecast was 97.9%, yet there was no unique first gun loss among those players in three seconds. T won.
- **Falcons vs Vitality, Inferno round 3, tick 27788.** CT3 had 28 HP after T3 hit them. The 93.7% prediction that CT3 alone would fall missed. Both survived the window and CT won.

Keep the second fight on the spectator screen. In player review, use their recording to mark when the kill feed, radar or a call first indicated a change elsewhere. Ask what they could still cover after that cue. A forecast does not establish that moving earlier would have won the round.

### Three seconds, ten players

Open [the exact-list drill](../../outputs/chimera16/dueldesk_local/weave.html). After the hit, pick every player who will fall within three seconds. Order does not matter. A missing or extra death counts as a miss. The bars show individual risk. Compare the listed combination's probability with the estimate under independence.

[First qualifying calls](development/weavecall.csv) with one named loss at 45% covered 1,226 of 1,784 rounds. The forecast averaged 55.6% and hit 736 times (60.0%), missing 490. Median warning was .30 seconds on hits. With multiple losses at 20%, 188 of 733 calls were correct. The model overestimated success (30.0% vs 25.6%). Of the correct calls only nine gave a full second before the first death.

- **G2 vs Natus Vincere, Dust2 round 10, tick 86828.** CT5 hit T3. The model gave 62% to losing exactly those two. CT5 fell first at +.06 seconds, T3 at +.66. CT won.
- **Natus Vincere vs Spirit, Mirage round 14, tick 131509.** T5 hit CT4. Both were forecast to fall together at 57%. T5 fell at +.25 seconds and CT4 survived the window. CT won.
- **MOUZ vs Spirit, Nuke round 1, tick 15777.** The model gave 80% to T1 being the only loss. Nobody fell in the next three seconds.

For spectator commentary distinguish a return kill from a save. In player review use the player's own recording and communications. Mark the first available teammate cue and when the player could actually cover the angle. Leave hidden opponents and forecasted deaths out of the advice.

### Review a potential chain of losses before the plant

Run [strandcall16.py](strandcall16.py) after the strand studies to build the [local replay viewer](../../outputs/chimera16/dueldesk_local/strand.html). It hides the recorded sequence until reveal and can isolate misses. Use the first qualifying pause per round for each [five-second forecast](development/strandcall.csv). Diamonds mark individual risk ranks. The forecast concerns the team outcome. All timing below measures lead to the first death on hits.

| Forecast and threshold | Calls / eligible rounds | Hits | False alarms | Mean forecast / observed | Median lead | Hits with ≥1s lead |
|---|---:|---:|---:|---:|---:|---:|
| Three or more fall, 50% | 125 / 1,811 | 94 | 31 | 61.5% / 75.2% | 0.42s | 19 |
| One side loses fewer, 70% | 213 / 1,811 | 175 | 38 | 77.0% / 82.2% | 0.63s | 59 |
| Anyone falls with no open sampled line or recent tracked exchange, 40% | 1,133 / 1,807 | 721 | 412 | 62.0% / 63.6% | 1.88s | 578 |

On Mirage, MOUZ vs SPIRIT round 23 at 30s after freeze, the 90% three-loss call preceded CT1, CT2 and CT5 falling at +0.42, +0.95 and +1.11s. Pause earlier to review whether teammates had a way to cover the opening fight. On Dust2, AURORA vs PARIVISION round 14 at 50s, the 71% call missed. Only T4 and T1 fell, both after four seconds. The short typical lead makes these useful replay bookmarks. The spectator model uses both teams' positions. Keep the slot rankings and hidden opposition out of player advice. Check the player's own view and available teammate cues before discussing a decision.

### Can the C4 get through?

Build the [offline C4 viewer](../../outputs/chimera16/dueldesk_local/braid.html) with [braidcall16.py](braidcall16.py). The diamond identifies the carrier at the pause, even if the bomb later changes hands. Each [rule](development/braidcall.csv) uses the first qualifying preplant pause per round. Individual and C4 risks use the pooled opening model. Round odds use the pressure model.

| Five-second question | Calls / eligible rounds | Hits | False alarms | Forecast / observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|
| Current carrier falls, 35% cutoff | 651 / 1,792 | 357 | 294 | 54.1% / 54.8% | 1.31s |
| New open access or plant, 50% | 341 / 1,811 | 243 | 98 | 67.5% / 71.3% | Endpoint only |
| Plant, 70% | 602 / 1,811 | 541 | 61 | 84.9% / 89.9% | 2.11s |

Open access uses the 600-unit carrier and 900-unit defender route bands at five seconds. Exclude carriers already near site from that call. Of the correct plant calls, 430 led by at least one second.

On Dust2, Natus Vincere vs Spirit round 13 at 80s, the 99% plant forecast landed at +4.06s with no deaths. On Inferno, Falcons vs Natus Vincere round 17 at 35s, a 97% forecast missed. T reached open access and won, but the plant had yet to happen at five seconds. For spectator commentary distinguish reaching the site from completing the plant. In player review ask which teammate had committed to cover the carrier and what the player could verify through their own view and communications. Withhold unseen opponent positions and model probabilities.

### Reading a crossfire

[Open the offline angle viewer](../../outputs/chimera16/dueldesk_local/focal.html) after running [focalcall16.py](focalcall16.py). The compass rotates with the subject. It shows relative bearings and distances for all living players. The two highlighted opponents in a crossfire have estimated views and loaded guns. We measure their separation in three dimensions at the exposed player.

[Of 274 exposures to multiple ready opponents](development/focalcover.csv), 36 had a second threat at least 60° from the primary threat. The exposed player died within one second in 29 of those 36 cases, versus 109 of 238 narrower cases. Adding separation to the model reduced one-second Brier from .17809 to .17034. The previous half-second's angle worked about as well. There are only 33 wide-exposure rounds.

| [Spectator calls](development/focalcall.csv) | Hits / calls | False alarms | Forecast / observed | Median lead on hits | Hits with ≥0.5s |
|---|---:|---:|---:|---:|---:|
| Wide crossfire, all exposures | 29 / 36 | 7 | 76.7% / 80.6% | 0.34s | 9 |
| Exact opening kill, any open line | 476 / 966 | 490 | 51.8% / 49.3% | 0.36s | 180 |
| Exact opening kill, no open line | 344 / 1,098 | 754 | 33.1% / 31.3% | 1.21s | 318 |

The kill lists use the first preplant forecast per round reaching 35% with any static opposing line or 20% without one. The named shooter and victim must produce the first opposing firearm kill within five seconds. Ties miss.

On Dust2, Falcons vs MOUZ round 16 at 90s, CT5 and CT2 had possible views 142° apart. T1 fell after 0.91s and T still won. On Ancient, MOUZ vs The MongolZ round 13 at 45s, CT1 survived the one-second window despite 151° separation and a 94% risk estimate. For player review rewind before the exposure. Check the player's own view and communications for the last moment they could stay covered until a teammate was ready. Keep unseen positions, spectator angles and conditional odds out of that advice.

### Review multiple fights at once

[Open the local matchup grid](../../outputs/chimera16/dueldesk_local/prism.html) after running [prismcall16.py](prismcall16.py). Select a live T and CT cell to see the estimated first damage direction. A pair counts if both players' next opposing firearm damage exchange is with each other. The calls are overconfident for named pairs.

| [First qualifying pause per round](development/prismcall.csv) | Calls / eligible | Hits | False alarms | Forecast / observed | Median lead | Hits ≥1s early |
|---|---:|---:|---:|---:|---:|---:|
| Two or more pairs at 25% | 473 / 1,811 | 252 | 221 | 50.3% / 53.3% | 0.23s | 27 |
| Named pair at 60% | 1,302 / 1,811 | 924 | 378 | 83.0% / 71.0% | 0.34s | 163 |
| Named pair without open lines at 35% | 950 / 1,810 | 506 | 444 | 62.3% / 53.3% | 0.88s | 211 |

Lead is measured on hits to the named exchange or the earliest matched exchange in a multiple-pair call. On Inferno, Aurora vs The MongolZ round 13 at 75s, CT2 hit T3 at +0.17s, CT5 hit T1 at +0.36s and CT1 hit T5 at +0.45s. CT won. On Mirage, FURIA vs MOUZ round 10 at 90s, the model gave T3 and CT5 a 99% chance of meeting first. T5 hit CT5 instead. In player review check which angle each teammate had agreed to cover before the contact. Leave the spectator grid and hidden opponent information out of the advice.

### Did the new forecasts give more warning?

[Review the entropy model locally](../../outputs/chimera16/dueldesk_local/lattice.html) after running [latticecall16.py](latticecall16.py). Each list takes the first qualifying pause per round. Lead ends at the named damage exchange or the earliest matching exchange for multiple pairs.

| [Spectator alert](development/latticecall.csv) | Calls / eligible | Hits | False alarms | Forecast / observed | Median lead | Hits ≥1s early |
|---|---:|---:|---:|---:|---:|---:|
| Two or more pairs at 25% | 582 / 1,811 | 310 | 272 | 43.8% / 53.3% | .33s | 42 |
| Named pair at 60% | 1,027 / 1,811 | 823 | 204 | 75.9% / 80.1% | .25s | 83 |
| Named pair without open lines at 35% | 876 / 1,810 | 482 | 394 | 52.0% / 55.0% | .81s | 177 |

The jump from 71% to 80% named accuracy mostly reflects which pauses triggered calls. At the [first crossing by either model](development/latticeaudit.csv), the old and new methods got 945 and 947 of 1,336 correct. Hits with a full second of warning fell from 163 to 158. Neither difference was decisive.

On Mirage, Falcons vs Spirit round 3 at 100s, CT1 hit T3 just .06s after a 99% forecast. On Ancient, PARIVISION vs Spirit round 1 at 80s, the model gave T1 and CT5 a 94% chance of meeting. No pair formed. For player review, replay a turn from the player's own view. Ask which angle they left, whether a teammate could cover it, and what cue they can actually identify. Keep the full grid and enemy locations in spectator review.

### Separating time to react from immediate contact

[Open the timing grid](../../outputs/chimera16/dueldesk_local/apex.html) after running [apexcall16.py](apexcall16.py). Select a live pair to see the chances of a mutual first exchange in each interval. The first alert per round must identify both the pair and the interval. The lists overlap.

| [Spectator call](development/apexcall.csv) | Calls / eligible | Hits | False alarms | Right pair, wrong time | Forecast / observed | Median hit lead |
|---|---:|---:|---:|---:|---:|---:|
| 1–3s at 20% | 1,143 / 1,811 | 282 | 861 | 229 | 27.0% / 24.7% | 1.59s |
| 1–3s without an open static line at 15% | 1,239 / 1,810 | 285 | 954 | 209 | 23.4% / 23.0% | 1.58s |
| Under 1s at 60% | 824 / 1,811 | 651 | 173 | 32 | 76.7% / 79.0% | 0.16s |

The constant-rate model got 196 of 1,452 one-to-three-second calls right at 20%. On the same 1,143 pauses selected by the new model it got 270 right, just 12 fewer. Most of the apparent improvement came from selecting different pauses. On Mirage, FUT vs Vitality round 19 at 90s, T1 hit CT5 at +1.766s as forecast. In PARIVISION vs Vitality round 9 at 45s, the model picked T2 and CT4. CT4 hit T5 at +1.969s.

[Trade warnings](development/apexhelp.csv) need an explicit deadline. With a second before the initial kill, only 23 of 403 first trade alerts at 5% were correct. Allowing the first kill earlier and requiring a second before the response gave 89 of 1,009 against 88 expected. Only 31 of those hits also left a second before the first kill.

In spectator review of FUT vs Astralis on Mirage round 10 at 65s, CT5 damaged T4 at +2.81s, killed T4 at +3.17s and died to T3 at +4.63s. T won. For player review, pause before the engagement using the player's own view. Ask what support was available, how quickly a teammate could reach the same angle, and where the first shooter could take cover. Keep the opponent grid out of that discussion.

### Five-second survival review

[Open the ten-player spectator view](../../outputs/chimera16/dueldesk_local/pulse.html) after [pulsecall16.py](pulsecall16.py). Each player's bar shows total death risk. Select a player to see how much comes from forecasts where they have a mutual first exchange and how much comes from other paths. These contributions sum to the total.

| [First named alert per round](development/pulsecall.csv) | Calls / eligible | Correct | False alarms | Forecast / observed | Median hit lead | Hits ≥1s early |
|---|---:|---:|---:|---:|---:|---:|
| Any pause at 50% | 1,331 / 1,811 | 903 | 428 | 66.2% / 67.8% | .86s | 399 |
| No open line at 30% | 1,149 / 1,810 | 549 | 600 | 46.4% / 47.8% | 1.86s | 414 |

The direct model named 880 and 533 correctly at those same pauses. The lists overlap. On Nuke, MOUZ vs Spirit round 3 at 60s, T3 fell after .97s. On Dust2, Falcons vs MOUZ round 17 at 40s, the model picked CT4 but T5 died after 2.83s. For player review, use only their own replay and team information. Ask when the player last had cover and how soon a teammate could respond. Keep the opponent risk bars in spectator review.

### Personal review without the spectator grid

[Open the private replay exercise](../../outputs/chimera16/dueldesk_local/crest.html) after [crestcall16.py](crestcall16.py). The viewer shows the player's slot, estimated flash state, anonymous step cue and two-second damage risk. Reveal shows only whether that player took firearm damage and the delay. The first qualifying pause per player per round is used in each list. Lists overlap.

| [Quiet pause, 10% threshold](development/crestcall.csv) | Calls / eligible | Hits | False alarms | Forecast / observed | Median hit lead | Hits ≥1s early |
|---|---:|---:|---:|---:|---:|---:|
| All quiet pauses | 2,698 / 17,990 | 342 | 2,356 | 13.0% / 12.7% | .98s | 169 |
| New step cue | 291 / 8,879 | 41 | 250 | 13.0% / 14.1% | .86s | 19 |

Compare two MOUZ vs Spirit pauses with a new step cue and possible flash impairment. On Dust2 round 1 at 65s, T3 had a 20.0% forecast and took damage 1.36s later. On Mirage round 3 at 95s, T2 had a 20.7% forecast and took no firearm damage in the window. Rewind your own recording. Could a teammate account for the sound? What cover was available during the flash? Most alerts are false alarms. The replay cannot establish what you heard or whether a rotation would have helped.

### Quiet moments with teammate activity

[Open personal review](../../outputs/chimera16/dueldesk_local/shore.html) after running shorecall16.py. The forecast assumes shared team telemetry. The player sees only their risk, possible step activity and flash state. Each list starts with the first qualifying pause per player per round. The two lists overlap.

| [Threshold](development/shorecall.csv) | Calls / eligible | Hits | False alarms | Forecast / observed | Median hit lead | Hits ≥1s early |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 4,785 / 17,990 | 737 | 4,048 | 13.9% / 15.4% | 1.05s | 392 |
| 20% | 442 / 17,990 | 105 | 337 | 23.0% / 23.8% | 1.11s | 58 |

Two examples involve a possible flash and recorded steps. In Falcons vs FURIA on Mirage, round 13 at 25s, T1 took damage 1.12s after a 33.5% forecast. In FURIA vs Vitality on Ancient, round 17 at 20s, T4 had a 45.0% forecast and took no firearm damage within two seconds. Rewind your camera and check how much cover you had during the flash. Could teammates account for the sound? Even at the higher threshold most calls are false alarms.

For spectator review only, the separate helper model named a successful trade in 115 of 348 first calls at 20% when the sampled line was blocked at impact and 375 ms later. It forecast 32.1% against 33.0% observed, with 233 false alarms and 37 hits at least one second early. Keep these opponent-specific forecasts out of player advice.

### Who will be nearby in five seconds?

[Open the spectator exercise](../../outputs/chimera16/dueldesk_local/tide.html) after running tidecall16.py. Look for at least two Ts and no CT within 900 route units of the model's chosen site five seconds later. Each list takes the first qualifying call per round while this formation is absent. Lists can overlap. Player probabilities use both teams' state and belong only in spectator review.

| [Threshold](development/tidecall.csv) | Calls / rounds | Hits | False alarms | Forecast / observed |
|---|---:|---:|---:|---:|
| 20% | 754 / 1,811 | 350 | 404 | 35.3% / 46.4% |
| 40% | 293 / 1,811 | 190 | 103 | 54.1% / 64.8% |

The first calls underestimated the frequency of this formation. On Inferno, PARIVISION vs Vitality round 23 at 85s, one T was nearby and three were there five seconds later. On Dust2, Spirit vs The MongolZ round 1 at 55s, the model gave a similar 86% chance. The Ts won, but there was no five-second sample. The formation forecast scored a miss. Check whether the approaching players could actually support each other from their angles.

### When does an apparent opening close?

[Try the updated spectator exercise](../../outputs/chimera16/dueldesk_local/bay.html) after running baycall16.py. Pause five seconds before the count check. Pick the most likely second attacker and follow the nearest defender's route before revealing both sides. The model sees both teams. Keep these predictions out of player advice.

| [First qualifying threshold](development/baycall.csv) | Calls / eligible rounds | Hits | False alarms | Forecast / observed |
|---|---:|---:|---:|---:|
| 20% | 720 / 1,811 | 344 | 376 | 36.5% / 47.8% |
| 40% | 297 / 1,811 | 196 | 101 | 55.7% / 66.0% |

The lists overlap. Both underestimate how often at least two Ts and no CT will be nearby. The five seconds refer to the count check. A player can cross the boundary earlier.

* **Natus Vincere vs Spirit, Dust2, round 30 at 85s.** One attacker nearby became four, with no defenders inside the region. The model gave 97%. Check whether the second arrival could actually trade the first.
* **MOUZ vs Vitality, Nuke, round 18 at 35s.** The model gave 83%. Three attackers arrived or stayed, but one defender reached the region too. The Ts still won. Watch the defender's path and line of sight before calling this a free entry.

### Review a five-second entry with all ten players

[Open the offline spectator deck](../../outputs/chimera16/dueldesk_local/cove.html). Select a slot to inspect recent movement, possible sight, step range, firing or lost health. Reveal the first two gun kills and compare who could return fire. The deck uses both teams' positions and belongs in spectator review only.

A separate [direct model](development/covecall.csv) learns a probability adjustment from first alerts in held training events. The 40% raw trigger selected 477 of 1,811 rounds. Its mean estimate changed from 56.7% to 51.7% against 246 hits (51.6%). The Brier gain remained uncertain. Of [231 misses](development/covedeck.csv), 130 had at least one CT nearby, 82 had too few attackers with no CT nearby and 19 lacked a sample. The 20% list had 355 hits and 566 misses. The five seconds measure time to the count check.

On Inferno, Aurora vs FURIA round 11 at 65s, T3 killed CT5 after 0.22s. CT1 killed T2 at 4.81s. That second kill left the opening killer alive through the exchange. Three Ts and one CT were nearby, so the formation call missed despite the T win. Check whether CT1 could have reached the opening killer.

### Can the helper return fire?

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/reef.html) and scrub the first half second after injury. Select a player to compare height and heading. The score uses the half-second mark. Review both sides only offline.

[At 40%](development/reefdeck.csv), 240 of 406 first alerts in 1,787 eligible rounds were right. The model forecast 63.1% against 59.1% observed. Of 166 misses and 240 hits, only 35 hits offered a full second of warning. The 20% list without an aligned covering player had 198 hits, 298 misses and 63 hits at least one second early.

On Dust2, MOUZ vs Vitality round 14 at 68.48s, CT2 had hit T5. CT5 was covering T1's route and hit T1 after 0.30s, then killed T1. On Mirage, Falcons vs The MongolZ round 8 at 99.45s, the same 63% estimate missed. No CT teammate intercepted T4 in time. Check the angle before explaining either outcome.

### Watch the second angle at impact

[Open the offline spectator deck](../../outputs/chimera16/dueldesk_local/inlet.html). Scrub the half second leading up to the injury. The score and suggested covering player use the injury tick throughout. Follow the helper's heading and then inspect the highlighted matchup from the other side. The replay uses both teams' locations. Keep these names and angles out of live player advice.

[Projected openings](development/inletdeck.csv) start with no estimated clear line from a covering teammate to the helper. The default trigger fired in 250 of 1,791 rounds. The forecast averaged 35.6% for a covering hit after 0.5 to 2 seconds. There were 90 timely hits (36%, median lead 0.91s), 27 hits too early and 133 other misses. Aim, distance and readiness picked the correct teammate for 74 of those 90 versus 55 by distance. Requiring a full second at the separate 8% threshold produced only 38 timely hits in 273 calls.

G2 vs MOUZ, Vertigo round 4, 92.80s after freeze. CT4 injured T5. Watch CT5 while T4 moves. The 60.7% call landed with 0.02s to spare when CT5 damaged T4. Compare PARIVISION vs Spirit, Ancient round 2 at 102s. The 61.7% call missed the requested lead. CT2 hit T1 after only 0.47s. Both rounds went to CT.

For player review after a possible footstep, check which new angles your own movement opened in the last quarter second. Review whether the crosshair was set before crossing. [The personal forecast](development/inletview.csv) flagged 710 first player-round cases at 25% and averaged 29.6%. There were 214 exchanges, 120 with half a second of lead, and 496 false alerts. An opening alone cannot locate an opponent or establish that moving was a mistake.

### Who can return the kill?

[Scrub the second before impact](../../outputs/chimera16/dueldesk_local/delta.html). Select any player to see their movement, shots, step messages and estimated two-second outlook. Green rings show recent opposing killers. Use this only for offline spectator review.

[First 50% trade calls](development/deltadeck.csv) reached 273 of 1,791 eligible rounds. The model averaged 60.6%, with 169 hits and 104 misses. Only seven gave a full second of warning. Delayed calls gave 131 hits in 549 alerts, including 56 a second early. The projected pair list got both names right in 287 of 815 calls.

Aurora vs NAVI, Mirage round 6 at 28.78s. T2 traded on CT2 after 0.20s and survived the two seconds. CT still won. On Nuke, Spirit vs Vitality round 8 at 14.09s, a similar 60% estimate missed. CT1 survived without trading and T won. Review the space gained after the exchange before attributing the result to the trade.

For personal review, check whether the weapon was ready as the angle opened. After possible steps, 242 of 781 first alerts led to contact, 539 missed and 134 offered half a second of lead. A positive clip alone cannot confirm the weapon could fire yet.

### Call the next fight with time to spare

[Open the paired replay](../../outputs/chimera16/dueldesk_local/estuary.html). Before revealing, inspect all ten slots at the kill and scrub back two seconds. Follow the two green rings. Consider who else could reach that angle first. Reveal to scrub the next three seconds for the pair and compare the estimated line with damage and kill ticks. This spectator tool uses both teams' locations. Keep its identities and angles out of personal advice.

[First alerts at 30%](development/estuarydeck.csv) required a blocked line and no mutual firearm damage in the prior half second. The alert reached 431 of 1,778 represented rounds. Mean estimate 36.3%, observed 34.3%. Of 431 calls, 148 landed in the one-to-three-second window, 96 came too soon and 187 produced no paired kill. Median lead on timely calls was 1.51s. The highest 100 list ranks the whole sample retrospectively.

* **Ancient, B8 vs MIBR, round 6 at 59.59s.** T1 traded on CT4 after 1.88s. The first sampled line appeared at 1.50s, just after the 1.47s damage tick. The 8 Hz samples cannot settle the precise instant of visibility.
* **Inferno, Aurora vs FURIA, round 4 at 106.09s.** A possible line opened at 0.12s. CT4 killed T5 at 0.17s, then T2 killed CT3 at 2.28s. Two separate opponents interrupted the forecast matchup. Watch the other players' routes before calling the return.

[Outside the original duel](development/estuaryalert.csv), the first 50% named kill call succeeded 465 times in 750 rounds, versus 61.8% forecast. There were 285 false calls and just 68 hits with a full second of lead. The 30% trade alert got 206 of 479, including 33 with a full second. Correct player selection alone leaves little time for advice.

For personal review, check the gap between equipping a loaded weapon and being able to fire. [After possible steps](development/estuaryview.csv), none of 782 half-second windows flagged by the timer had a firearm discharge. On Anubis in round 1 at 35.5s, a CT switched from knife to USP-S with nine rounds. The estimated wait was 61 ticks and damage arrived 53 ticks later. Review whether the weapon was ready before crossing. No evidence here establishes what the player heard or whether waiting would have changed the result.

### Look beyond the first two players

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/ford.html). Scrub the second before impact and choose a player outside the duel. Check which opponent is the strongest threat, which ally might cover them and whether a different opponent could intervene. Links and forecasts stay fixed at impact. Reveal the full two-second kill sequence before explaining who gained ground.

[Across 1,791 eligible rounds](development/forddeck.csv), a first delayed-loss call at 25% reached 856 rounds. The model averaged 33.3% and 308 calls landed (36.0%). Of 548 misses, 91 players died too soon. Only 155 hits gave a full second of lead. First trade calls at 30% landed 221 times in 516 attempts, with 32 at least a second early. These are replay prompts. The model uses information from both teams.

* **Dust2, NAVI vs Spirit, round 3 at 76.88s.** CT3 had a 40% trade chance and killed T3 after 1.22s. CT3 survived the window. T won the round. Check the routes left open after the return kill.
* **Mirage, Falcons vs The MongolZ, round 23 at 62.91s.** T3 had a 40% chance to kill and survive. T2 was the strongest covering link. CT3 killed T2 after 0.09s and T3 after 0.69s. T still won. Pause on the first loss and reassess whether anyone else could cover T3.

For personal review, use only your own equipment, movement and friendly information. [Check the weapon switch](development/fordview.csv) on Dust2 round 24 at 60s. T1 switched from a smoke to a Desert Eagle, had an estimated 47 ticks left to fire and took damage after 28. Compare the equip animation with when you crossed. The possible step is a demo estimate. We cannot tell whether the player heard it or whether braking would have helped.

### After a trade, who is already near the site?

[Open the carrier drill](../../outputs/chimera16/dueldesk_local/grove.html). You have C4 outside a plant zone after a recent T gun kill. Scrub two seconds of friendly routes to your closest site. Check which teammates are already close enough to help and whether the gap is widening. The display assumes shared friendly information and uses public counts. Opponent positions stay hidden.

[Adding teammates’ route distances](development/groveview.csv) improved the 15-second plant forecast from .15076 to .13949 across 1,989 eligible pauses. On 370 trade pauses the gain was .00942 [.00181, .01706]. The trade-only round-win gain remains uncertain.

[First calls at 60% after trades](development/grovedeck.csv) covered 59 of 349 eligible rounds. The model expected 73.1% success. It got 45 right, missed 14 and gave at least five seconds of lead on 38 hits. Median lead among hits was 7.02 seconds.

* **Dust2, Aurora vs PARIVISION, round 20 at 50s.** T4 traded 2.86 seconds ago. As T1 you are 900 route units out. T3 and T4 are 278 and 24 away. Including their routes raises the estimate from 46.6% to 79.3%. The plant came 6.81 seconds later and T won.
* **Inferno, Falcons vs Vitality, round 19 at 60s.** As T3 you just traded and are 137 route units out. Two teammates are within 600, both behind you. The estimate is 70.7%. No plant followed and CT won. Check whether the teammates could cover the approach before treating their proximity as protection.

Across all calls, 239 of 305 became plants. In 34 misses T still won without planting. A missed plant forecast alone is insufficient evidence of a bad play.

### Can a teammate return fire?

[Open the C4 spacing drill](../../outputs/chimera16/dueldesk_local/haven.html). Scrub the preceding two seconds of friendly spacing. Review the gap to the teammate who could answer a hit on you. The bars show straight 3D distances, so check walls and elevation in the demo. The drill shows no hidden opponent positions.

[Outside plant zones](development/havenview.csv), a teammate damaged the shooter within one second on 102 of 451 carrier hits when the closest ally was within 300 units, versus 8 of 170 beyond 600 with an ally alive. Closer groups encountered more gunfire. Overall risk of taking an unanswered hit was similar. These observations cannot establish that closing the gap improves survival.

[First 25% warnings](development/havendeck.csv) reached 529 of 1,792 rounds. Mean forecast 38.6%, observed 34.8%. Of 184 hits, 86 gave at least one second of warning. Among 345 misses, 23 involved an ally answering the shot. A short round can leave too little time for a reply.

* **Inferno, PARIVISION vs Vitality, round 17 at 30s.** As T5 you have T2 and T3 within 300 units. The estimate of an unanswered hit was 54%. You took damage 1.20 seconds later and T2 answered after another 0.55 seconds. You still died and CT won. Separate the return shot from whether the carrier survived.
* **Mirage, Falcons vs Vitality, round 6 at 90s.** T4 was 160 units away. The model put unanswered damage at 63%. There was no unique first hit within three seconds. T planted at +11.42 seconds and CT won.

### Who can answer a hit on you?

[Open the player drill](../../outputs/chimera16/dueldesk_local/isle.html). Scrub the last two seconds before a warning. Check the gap to your closest teammate and review whether either of you could cover the other's angle. The bars measure straight distance in 3D. Use the demo to check intervening walls. The review hides opposing positions.

[Across 8,770 hits with a living ally](development/isleview.csv), an ally damaged the shooter within one second on 598 of 2,890 hits with an ally within 300 units, versus 153 of 3,710 beyond 600. Similar differences remained with exactly three alive. Spacing helps predict a reply. These observations cannot show that moving closer would have improved survival.

[The wide-radius sound list](development/isledeck.csv) takes the first warning above or equal to 20% per player and round. Anonymous demo sound estimates do not establish hearing or identify gunshots. Of 18,053 player-rounds, 2,408 had a qualifying cue and 868 triggered a warning. Mean predicted risk was 32.1%. There were 264 unanswered hits (30.4%), 604 misses and only 103 hits with at least a second of warning. Median lead was 0.68 seconds. Use this for replay review.

* **Dust2, MOUZ vs Vitality, round 11 at 85s.** As CT5, your one remaining teammate closed from 1,342 to 1,058 units. The 64% warning preceded a hit by 1.31 seconds. No ally answered within a second. You died and T won.
* **Mirage, Falcons vs Spirit, round 6 at 15s.** As CT3, you turned 23° with two allies within 500 units. The 49% warning missed. You took damage after 0.23 seconds, an ally answered 0.83 seconds later and CT won.

### Cover the crossing

[Open the teammate drill](../../outputs/chimera16/dueldesk_local/jetty.html). You are the closest living teammate to the player under review. Scrub the two seconds before the warning. The arrows show both aim directions relative to yours at pause. Check the actual walls and elevation in the demo before deciding whether you could cover the same angle.

[Training for advance warning](development/jettyview.csv) found 84 qualifying events per 1,000 calls versus 23 using the same inputs to predict a delayed unanswered hit alone. This budget comparison selected thresholds retrospectively. The stricter target requires a first gun hit on your teammate one to three seconds ahead with no friendly damage to that shooter in the following second. You must survive through the hit. Neither of you may fire and you cannot take gun damage before the first second passes.

[At the fixed 7.5% threshold](development/jettydeck.csv), warnings covered 1,265 of 17,422 observer-rounds. Mean forecast 8.68%, observed 8.70%. There were 110 successes and 1,155 misses. Median lead was 1.91 seconds and 46 successes gave at least two seconds. Possible footsteps helped identify these moments. The demos cannot tell us who heard them. With this many false alarms, use these examples to review spacing.

* **Mirage, PARIVISION vs Vitality, round 22 at 80s.** As CT5, the gap to CT3 grew from 647 to 1,192 units. CT3 took damage 2.61 seconds after the 11% warning. Nobody returned damage within the second and T won.
* **Dust2, Natus Vincere vs Spirit, round 12 at 105s.** As CT1, the gap to CT4 narrowed from 908 to 591. The 9% warning missed because you answered 0.11 seconds after CT4 took damage. Check whether your gunfire was already underway. CT won.

### After the first hit

[Open After the first hit](../../outputs/chimera16/dueldesk_local/keel.html) locally. Pause half a second after a teammate is hurt. You are their nearest living teammate. Neither of you fired during that half second. Scrub back to the hit and check how your view and spacing changed. Could you cover their next move from where you are? The diagram omits walls and floors.

[The teammate-only cue](development/keelview.csv) estimates a possible footstep within 1,100 units of the injured player, excluding bins with overlapping friendly activity. This is for replay review. It cannot establish what anyone heard. Spacing differed across groups and the adjusted difference in 50 matches was uncertain.

[First qualifying calls](development/keeldeck.csv) covered 97 of 1,473 eligible rounds. A success requires another gun hit on your teammate one to three seconds ahead, no ally damaging the shooter within the next second and you surviving through the hit. If you take gun damage or either of you fires before one second it misses. There were 14 successes and 83 false alarms. Mean forecast was 13.3%, observed 14.4% (series interval 8.2% to 21.1%). Median successful lead was 1.80 seconds. When both players had a possible cue, only 7 of 147 calls succeeded. These alerts are too noisy for live advice.

* **Mirage, Falcons vs Vitality, round 18 at 91.70s.** As CT1, you closed the gap to CT5 from 624 units at impact to 515 at the pause. CT5 took another hit 1.19 seconds later. No ally answered within a second.
* **Mirage, FURIA vs MOUZ, round 8 at 41.09s.** As CT4, you closed from 976 units to 941. CT5 took another hit just 0.56 seconds later. This missed the lead requirement.
* **Dust2, MOUZ vs Spirit, round 20 at 82.66s.** As CT5, you moved from 1,873 to 1,917 units away from CT2. The 15% forecast was a false alarm. CT2 had no unique follow-up hit within three seconds.

### After your kill

[Open After your kill](../../outputs/chimera16/dueldesk_local/larch.html) locally. Half a second ago you took gun damage. You got a kill and are still alive. Pause before revealing the next exchange. How far is your nearest teammate? Is there cover you can reach while keeping their support? Check the actual walls and floors in the demo.

[The personal forecast](development/larchview.csv) asks whether another opponent will kill you within two seconds of your last kill. Unlike the spectator sequence test, another kill can occur between those events. Adding a possible nearby footstep over the preceding half second improved Brier from .124604 to .122198 in 1,946 cases (gain .000615 to .004164). The signal survived removing two demos missing step reports. Restricting steps to those strictly after the kill gave an uncertain gain. Comparing against the previous window or a teammate's estimated cues was inconclusive at one case per round. A step report cannot tell us who heard it.

[At the first eligible pause without an estimated opponent on screen](development/larchdeck.csv), 85 of 360 players with a possible step were traded (23.6% observed, 24.1% forecast), versus 81 of 799 without one (10.1% observed, 12.5% forecast). Treating every step as a warning would give 275 false alarms. Only seven of the 85 trades left a second before either a new hit, your next shot or death. At a separate 30% threshold across all 1,219 rounds, 105 of 225 warnings were correct. Median time to death was just 0.33 seconds. Use this to review how you approached the fight.

* **Ancient, Natus Vincere vs Spirit, round 34 at 82.06s.** CT2 had 73 HP, stayed almost stationary and had a teammate 2,501 units away. The forecast was 24%. CT2 was hit after 1.31 seconds and died after 1.50. Check which cover was reachable before shooting again.
* **Inferno, Natus Vincere vs Vitality, round 3 at 26.91s.** CT5 had 37 HP, moved 38 units and turned 80°. The 38% warning missed. CT5 avoided the trade. The turn alone cannot explain why.

The second menu option in the earlier Isle, Jetty and Keel pages now displays the correct group name. The cases and scores are unchanged.

### Before the next fight

[Open Before the next fight](../../outputs/chimera16/dueldesk_local/marsh.html) locally. The pause comes before the player's next shot. No personal gunfire, health decline or sampled opponent on screen occurred in the preceding second. Two or more opponents remain. The gold marks show possible step activity in eighths of a second. Missing messages can look like silence. The demo does not reveal what the player heard.

The card separates two questions. How likely are you to get a kill in the next three seconds and survive that tick? If that happens, how likely is a different opponent to kill you within two seconds of your kill? Multiplying those probabilities gives the chance of both events. A high conditional risk can coexist with a low chance of the whole sequence.

[Before the fight](development/marshview.csv), 458 of 189,478 eligible player pauses led to that sequence. Across 8,957 team pauses with differing step estimates, players with a possible cue got a kill 7.40% of the time versus 1.73% for their quiet teammates without that cue. The full trade sequence occurred in 1.45% versus 0.16%. Location, spacing and the chance of contact can explain part of that difference. Counting recent intervals with activity helped mainly in predicting the kill. The advantage over older activity or team counts remained uncertain.

[The step count list](development/marshdeck.csv) takes the highest qualifying forecast at the first 2% crossing per round. It covered 1,192 of 1,811 rounds. The average estimate was 3.04% and the observed rate was 3.61% (43 successes, 1,149 false alarms). Only 19 successes had at least a second before firing, exchanging damage or getting the kill. Median lead to a first personal firearm event or kill was 0.88 seconds. Use these to review pre-fight decisions. The false alarm rate makes this unsuitable for live warnings.

**Watch the forecast update after reveal.** In 695 matched cases with both a kill and a later injury review, conditional trade Brier improved from .130543 to .119260 after a median 2.13 seconds. The improvement was uncertain in the 643 cases with no estimated opponent on the later screen. This comparison selects only cases that reached both stages after the fact.

* **Dust2, Natus Vincere vs Spirit, round 8 at 45s.** As CT3, your closest teammate was 1,347 units away. The step-presence model put the full sequence at 3.05% and trade risk given a kill at 25.4%. You got the kill at +2.30s. The later estimate rose to 27.6% at +2.59s. You died at +3.41s. Check which route back to cover was available before firing.
* **Mirage, FURIA vs Spirit, round 23 at 85s.** CT5 got a kill at +1.77s. Conditional risk fell from 24.0% to 19.8%. CT5 died at +4.88s, outside the trade window. That later death still deserves review.

### North · Is there time to get cover?

[Open A second to prepare](../../outputs/chimera16/dueldesk_local/north.html) locally. Before revealing the answer, trace the friendly paths. Could your teammate cover your next move? Where could you stop safely? The diagram omits walls and elevation. Gold marks show possible steps with no nearby friendly match. Missing reports look like silence. We cannot tell what you heard.

[Across 196,265 quiet player pauses](development/northview.csv), personal step counts helped predict shooting or exchanging gun damage with one to five seconds of lead. A shot can miss. Any earlier personal shot, opposing damage exchange, kill or death spoils the warning. Personal counts improved Brier over squad counts by .000605 and over older counts by .000135. Predicting who dealt damage first got slightly worse.

[First 40% warnings](development/northdeck.csv) covered 692 of 1,811 rounds. The average forecast was 45.6% and 277 warnings succeeded (40.0%, series interval 37.1–43.4%). Median lead was 2.45 seconds. Of those 277, 180 gave at least two seconds and 235 involved gun damage. Among 415 misses, 157 had early activity and 258 had no gun activity within five seconds. Use these for replay practice only.

* **Mirage, Natus Vincere vs Spirit, round 15 at 90s.** CT1's nearest ally closed from 784 to 710 units in half a second. The estimate was 60.7%. CT1 dealt damage at +2.36s, took damage at +3.48s, then got a kill at +4.11s. CT won. Check whether both players could actually cover the same angle.
* **Ancient, G2 vs Natus Vincere, round 15 at 20s.** CT5's gap grew from 524 to 777 units in two seconds. The estimate was 54.4%. CT5 fired at +0.38s. Review the earlier decision to separate. The warning came too late.
* **Nuke, Spirit vs Vitality, round 6 at 70s.** CT2's estimate was 55.2%. No personal gun activity followed within five seconds. A forecast alone gives no reason to reveal your position.

### Oak · A shot or a hit?

[Open the local replay cards](../../outputs/chimera16/dueldesk_local/oak.html). Follow the friendly trails and decide where you could break contact. Gold bars mark possible steps. Missing reports resemble silence and the demo cannot tell what you heard. The plot lacks walls and elevation.

[The damage list](development/oakdeck.csv) requires a gun hit in either direction one to five seconds ahead with no earlier personal shot, opposing damage exchange, kill or death. At 40% it covered 97 of 1,811 rounds. There were 44 successes against a mean forecast of 42.4%. Of the 53 misses, five had timely fire without damage, 17 had early activity and 31 had no gun activity. Successful warnings gave a median 2.31 seconds before first gun activity. These are replay exercises.

[Recalibrating the same 692 North activity calls](development/oakview.csv) lowered the mean forecast from 45.6% to 42.3% against 40.0% observed. Brier improved from .243777 to .240250. Previous quiet pauses helped across all player forecasts, with no reliable increase in first-warning precision.

* **Dust2, FURIA vs The MongolZ, round 8 at 70s.** CT5's closest ally closed from 1,199 units to 943. The revised damage estimate was 52%. CT5 fired at +2.00s and died at +4.92s. Check the route to cover after the first shot.
* **Dust2, Monte vs paiN, round 5 at 80s.** CT5 fired at +0.30s, dealt damage at +0.59s and died at +0.89s. The warning came too late. Rewind to the decision to take the angle.

### Pine · Could a teammate see the same angle?

[Review the friendly trails](../../outputs/chimera16/dueldesk_local/pine.html). Before reveal, check your route back and whether an ally has a loaded weapon and a similar facing. The trail shows the nearest teammate. The alignment flag checks all living allies. Walls, floors and the time to ready a weapon can defeat apparent support. Gold marks are possible steps recorded in the demo. Hearing is unknown.

[Incoming at 25%](development/pinedeck.csv) selected 539 of 1,811 rounds. A success requires incoming gun damage one to five seconds ahead without earlier personal fire, opposing damage, kill or death. There were 151 successes (28.0% against a mean estimate of 28.9%) and 388 misses. Median lead on successes was 2.38 seconds to activity and 2.92 seconds to damage. On 94 successes the player fired first, on 54 they took damage first and three tied. Use this for replay review only.

[Among the calls with an ally under 600 units away](development/pineview.csv), 32/126 players with an aligned, armed teammate fired without receiving gun damage or dying through the horizon. With no such teammate it was 14/112. Only 16 and six respectively actually dealt gun damage. This exploratory association cannot establish protection or justify grouping closer.

* **MOUZ vs Vitality, Dust2 round 13 at 35s.** CT3 had an aligned teammate. A 37.7% incoming estimate missed. CT3 got a kill at +1.91s without taking gun damage. Check whether a return shot was possible from the ally's angle.
* **Falcons vs MOUZ, Dust2 round 18 at 95s.** CT4 also had an aligned teammate, with the nearest ally only 228 units away. CT4 died at +4.34s. Look for the first moment their lines diverged.
* **B8 vs MIBR, Ancient round 13 at 30s.** CT3 took gun damage at +2.59s, fired one tick later and died at +2.73s. Review the position before contact. The first hit left very little time to react.

## Quay · Who can cover you before you draw the C4?

Open the [local carrier replay](../../outputs/chimera16/dueldesk_local/quay.html). Pause outside the zone with C4 in inventory and a different item selected. Trace the nearest teammate's movement. If you switch now, who could respond to a shot? Check the actual angle in the demo. The trail omits walls and elevation. Anonymous step marks estimate possible exposure. They cannot tell us what the player heard. The card assumes friendly telemetry and withholds opponent locations.

Each list takes its first qualifying pause per round. [Across 1,791 eligible rounds](development/quaydeck.csv), 254 crossed the 50% personal plant threshold. The original holder completed 157 timely plants with median lead 6.64s, against a mean forecast of 63.1% and observed 61.8% (55.3–68.3%). Of 97 misses, 13 still planted but had activity in the first second. The ten-second clock starts at the pause. An early shot, damage exchange, personal kill, death or plant fails the lead requirement. The [carrier tests](development/quayview.csv) found no clear extra benefit from individual step timing or matching the escort's activity to the right player. These are offline development prompts.

* **NAVI vs PARIVISION, Inferno round 1 at 70s.** T4 fired at +1.33s and planted at +7.61s. Look for when the carrier was free to switch.
* **Aurora vs The MongolZ, Inferno round 17 at 50s.** The 88.6% forecast missed. T3 fired at +1.67s and died at +3.94s. Was anyone close enough to take the next fight?
* **G2 vs Spirit, Mirage round 6 at 35s.** T4 had a 63.1% estimate. Another player planted at +9.73s. Review the handoff separately from whether the team reached site.
* **G2 vs MOUZ, Vertigo round 7 at 70s.** T4 fired after just .05s, planted at +5.22s and died at +5.36s. The forecast came too late to count. Rewind before evaluating cover.

The other three lists overlap. Gun damage matched 227 of 558 alerts, firing 407 of 812 and death 112 of 328. Median lead on matches was about four seconds. Inspect misses before using any pattern in review.

## Reed · Who makes first contact beside the carrier?

Use the [local escort replay](../../outputs/chimera16/dueldesk_local/reed.html). Before revealing the outcome, trace the carrier's aim and your own route. Would turning leave the carrier without cover? Inspect walls and elevation in the demo. The card shows only friendly trails and estimated anonymous steps. It assumes friendly telemetry. Missing signals can look like silence.

Here contact means giving or taking gun damage within ten seconds before a plant. The carrier is outside the zone with C4 unselected. The first-contact list requires at least two other Ts within 900 units. The first second must pass without a plant, gunfire by those candidates, their damage exchange, kill or death. A tie misses.

[Among 2,969 pauses with one qualifying first participant](development/reedview.csv), using how teammates face and move relative to each other plus both routes identified 59.7%, versus 57.6% for the shortest route to the carrier's nearer site. Across all 29,828 eligible player observations including no event, Brier improved from .086126 for fitted distance to .084460. Recent personal step timing gave a small improvement over shifted or reassigned timing for any contact.

[First alerts at 35%](development/reeddeck.csv) covered 408 of 1,673 eligible rounds. The player named was correct 170 times (41.7% versus 40.7% forecast, 4.26s median lead). Of 238 misses another candidate was first 60 times, 77 failed the lead requirement and 101 had no unique qualifying event. On those exact alerts shortest route tied the model within uncertainty. The less specific any-contact list matched 355/689 with 4.20s median lead.

* **Falcons vs Vitality, Inferno round 1 at 50s.** T2 was farther by route but advancing faster. T2 dealt gun damage at +4.50s. Check where the two paths separated.
* **Falcons vs NAVI, Inferno round 4 at 55s.** T3 was the 49.6% pick. A teammate made first contact. T3 fired at +7.38s without exchanging gun damage. Watch the angle while the gap widens.
* **G2 vs NAVI, Dust2 round 16 at 105s.** T4 took damage at +1.44s and died at +1.70s. A teammate planted at +6.31s. Review the time available to support T4.

**Spectator replay.** In MOUZ vs Vitality, Mirage round 6, a teammate died at tick 44175. T4's last active C4 input was 44189, the C4 was deselected by 44197 and T4 killed the same opponent at 44278, then planted at 44734. Review the trade and the later plant separately. The sequence cannot tell us what prompted the switch.

## Shoal · Can the other player take the next shot?

Use the [local paired replay](../../outputs/chimera16/dueldesk_local/shoal.html). Scrub both friendly trails before revealing the result. At the current spacing, could the other player reach the angle without crossing the carrier's path? Check the walls and levels in the demo. Readiness is estimated at pause and may change before contact. Gold marks indicate possible nearby steps. A demo cannot tell us what the player heard.

[Contact](development/shoalview.csv) means either player deals or receives gun damage before a plant and within ten seconds. Both need the first second free of their own gunfire, damage exchanged with opponents, personal kill, death or team plant. Predicting this lead first and contact second improved Brier from .161237 to .159908 on 34,493 nearby pairs. Predicting a follow-up shot showed a smaller, uncertain gain.

[Across 1,764 eligible rounds](development/shoaldeck.csv), 765 crossed 50% for contact. Of these, 418 matched (54.6% versus 56.3% forecast) with median lead 4.44s. Of 347 misses, 118 failed the one-second requirement. There were 95 partner shots within one second of a clear first exchange, 70 without a preceding partner shot in the second through contact. Only 30 involved partner damage to the same opponent and six were trades. The separate 15% follow-up list had 115 hits and 551 misses. The misses are a reason to check whether help was possible.

* **G2 vs MOUZ, Inferno round 16 at 80s.** T3 made contact at +8.42s and died four ticks later. The carrier fired 48 ticks after contact and killed the same opponent at +61 ticks. Review how long it took to get a shot.
* **The MongolZ vs Vitality, Dust2 round 4 at 75s.** T3 dealt damage at +4.78s. The carrier hit the same opponent three ticks later. The shots could already have been underway. T3 survived the exchange.
* **FURIA vs Vitality, Overpass round 14 at 105s.** T5 was only 51 units from the carrier. The carrier took damage at +2.81s and died .34s later. T5 did not fire in the follow-up window. Check whether both had an angle despite their proximity.
* **NAVI vs Spirit, Dust2 round 16 at 90s.** The 71% call missed. Neither paired player exchanged gun damage in the window. Look for a reason they could safely stay out of the fight.

## Tarn · Can either teammate cover the next peek?

Open the [local paired replay](../../outputs/chimera16/dueldesk_local/tarn.html) after running tarnview16 and tarndeck16. Scrub two seconds of friendly movement. Before reveal ask who could actually swing with whom, whether their gun is ready and how long it would take to reach the next angle. Gold marks are approximate step reports for the displayed player. The review assumes teammates share information. It offers no enemy location. Only the reveal uses later events.

[First calls per round](development/tarndeck.csv) on overlapping lists require a full second before activity and a unique first incoming gun hit within eight seconds. Follow-up runs for up to two seconds after impact. A team answer requires another player to damage the attacker with a gun. A shot elsewhere, the victim returning fire and a trade kill are different events.

| Forecast | Calls / eligible | Matches | Misses | Mean forecast | Observed | Median to hit on matches |
|---|---:|---:|---:|---:|---:|---:|
| Named first victim | 346 / 1,506 | 104 | 242 | 29.9% | 30.1% | 3.55 s |
| No team answer | 618 / 1,811 | 219 | 399 | 33.9% | 35.4% | 3.80 s |
| Death without team answer | 691 / 1,811 | 158 | 533 | 22.9% | 22.9% | 3.69 s |
| Partner fires | 600 / 1,811 | 128 | 472 | 17.7% | 21.3% | 3.75 s |

[Assignment controls](development/tarnview.csv) use quiet nearest-teammate pairs with a recent step proxy near only one member. Beyond 900 units, among 1,061 qualifying injuries, the model picked 757 victims, a version without the role cue picked 691 and simply picking the member with the report got 771. The distance split was exploratory. Close pairs showed no clear gain. The 104/346 prospective result includes 59 early interruptions. Use this as a replay prompt. The false alarms make a confident warning hard to justify.

- FaZe vs MOUZ, Ancient round 22 at 100 seconds. CT4 and CT5 closed from 897 to 662 units. The no-answer alert missed. CT5 was hit 2.08 seconds later and died 0.17 seconds after impact. CT4 traded at 0.70 seconds and CT won. Check what angle was already available to CT4.
- G2 vs MOUZ, Inferno round 2 at 50 seconds. The gap stayed over 2,300 units. CT5 took damage after 4.05 seconds and returned fire almost immediately. CT1 fired two seconds after impact. No teammate damaged the attacker in that window and T won. Distance by itself cannot tell us whether help was feasible.

## Umber · Are both players in the fight?

[Open the local replay](../../outputs/chimera16/dueldesk_local/umber.html) after umberview16 and umberdeck16. Scrub the paired paths and check weapon readiness. Ask who could reach the next angle in time. A shot or taking or dealing gun damage counts as involvement. The display uses friendly tracks, approximate step reports and shared team information. It cannot tell whether either player heard a sound. Look for the first actual shot from each player after reveal.

[First calls in 1,811 eligible rounds](development/umberdeck.csv) require one second of lead and use up to eight seconds of follow-up. Lists overlap. Lead is the median time to first tracked activity on matches.

| Target | Matches / alerts | Misses | Expected | Observed | Lead |
|---|---:|---:|---:|---:|---:|
| Both involved | 196 / 558 | 362 | 35.5% | 35.1% | 2.30 s |
| Only one | 128 / 311 | 183 | 42.6% | 41.2% | 3.22 s |
| Either exchanges gun damage | 420 / 872 | 452 | 49.2% | 48.2% | 2.84 s |
| Same opponent within two seconds | 123 / 1,092 | 969 | 13.0% | 11.3% | 3.05 s |

[Assignment checks](development/umberview.csv) show a small improvement when step reports are assigned to the correct players. In the 196 true joint cases only 140 pairs both fired and 88 exchanged gun damage with the same opponent within two seconds. Of the 56 pairs where at least one never fired, 42 already had a death by the second player's involvement. Treat the win-rate difference as strongly confounded by survival.

- MOUZ vs Spirit, Dust2 round 15 at 85 seconds. T5 took a hit at +2.34 and T1 at +2.44 from the same opponent. Only T1 fired. Both died by +3.62. Check whether the spacing put both in danger at once.
- G2 vs Spirit, Nuke round 15 at 90 seconds. The gap shrank from 113 to 77 units. A 57% joint forecast missed. Only T3 was involved, took damage at +5.34 and died at +5.55. T won. The short gap alone says little about access to the same line.

**Spectator only.** [Opening kill calls](development/umbercall.csv) reached 1,325/1,702 at the 50% threshold with median lead 1.22 seconds. Requiring the first kill to come after at least one second gave 871/1,586 at the 40% threshold, including 489 with at least two seconds of lead. Predicting a subsequent direct trade at the 5% threshold yielded only 118/1,275. Avoid announcing an imminent trade. In G2 vs Spirit on Nuke, round 10 tick 72007, smoke screened all 17 candidate rays and the nominated pair never exchanged damage within five seconds. In NAVI vs PARIVISION on Mirage, round 9 tick 75002, all 12 were screened yet the pair exchanged damage 47 ticks later. Keep those opposing positions off player cards.

## Vale · What changes half a second after a teammate is hit?

[Open the replay](../../outputs/chimera16/dueldesk_local/vale.html) after valeview16 and valedeck16. Scrub the last second, then advance half a second before revealing the outcome. The update shows your movement, turn and teammate status if you are still eligible. It assumes shared friendly information. Step marks estimate possible sounds. Neither hearing nor intent is known.

[First calls per round](development/valedeck.csv) cover 1,784 eligible rounds. Look ahead three seconds or until round end. The observer had no gun discharge during the preceding half second. Each list can select a different teammate or injury.

| Target | Hits / calls | Misses | Forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|
| Fire before taking gun damage or dying | 674 / 1,075 | 401 | 64.1% | 62.7% | .42 s |
| Same with half a second to act | 515 / 1,444 | 929 | 36.5% | 35.7% | 1.27 s |
| Take gun damage before firing | 123 / 496 | 373 | 24.1% | 24.8% | .36 s |
| Damage original attacker before being hit or dying | 306 / 1,375 | 1,069 | 22.3% | 22.3% | .67 s |

[The half-second update](development/valeview.csv) improved predicting a first shot beyond current status and estimated sight by .000273 [.000066, .000479] across 26,418 eligible observations. The gain for damaging the attacker was concentrated after the ally died. With the ally still alive the change was inconclusive. Only 124 of 306 matching return-damage alerts involved damage before the ally died within the window or an ally surviving the window.

- Falcons vs Vitality, Mirage round 14 at 68.50 seconds. T1 moved 115 units and turned 63° in half a second, fired at +.66 and hit the attacker at +.86. CT won.
- G2 vs Vitality, Dust2 round 11 at 44.28 seconds. T4 died at +.30. T5 moved 91 units and turned only 4°. The firing estimate rose from 51% to 56%, yet T5 died without firing at +.67. Check which movement actually opened a line to help.

## Wake · Could you still help when you fired?

[Open the replay](../../outputs/chimera16/dueldesk_local/wake.html) after wakeview16 and wakedeck16. Select a list, scrub through the first hit and advance to the next estimate before revealing the result. The pause falls ⅛, ¼, ½ or one second after impact. You have yet to shoot, take gun damage or die since the hit. A downed teammate's marker stays at impact. The viewer assumes shared friendly telemetry. Anonymous footstep marks estimate possible sounds. Neither perception nor a call from a teammate is recorded.

[First alerts per round](development/wakedeck.csv) start from 1,774 eligible rounds with the ally still up and 1,664 with the ally already down. Lists overlap. Count shots before taking gun damage or dying, through three seconds after impact or round end. A shot can be at anyone. Hit back requires gun damage to the original attacker.

| Target | Hits / calls | Misses | Forecast | Observed | Median lead from pause |
|---|---:|---:|---:|---:|---:|
| Fire while ally lives | 495 / 1,117 | 622 | 44.4% | 44.3% | .27 s |
| Same with at least .5 s lead | 140 / 629 | 489 | 22.3% | 22.3% | 1.21 s |
| Fire after losing ally | 403 / 538 | 135 | 74.1% | 74.9% | .22 s |
| Hit back after losing ally | 232 / 771 | 539 | 27.6% | 30.1% | .43 s |

Among the first list's 1,117 calls, just 128 damaged the attacker before losing the ally and before being hurt or dying. Another 148 observers fired first only after losing the ally. Teams won 293/495 when the observer fired while the ally lived and 58/148 when firing came after the loss. Grouping by a subsequent death already separates teams by a major disadvantage. This comparison cannot show what firing sooner would have changed.

[Updating the estimate](development/wakeview.csv) showed where a turn helped prediction beyond displacement, status, estimated sight, steps and gunfire. One second after impact with the ally still up, adding the observer's yaw change improved firing Brier by .000160 [.000058, .000251]. It beat the previous turn and another helper's turn. Half a second after impact with the ally already down, it improved hitting back by .000174 [.000048, .000293]. Reversing the turn and refitting was inconclusive. There is no basis for recommending a direction. At one second, updating health, roster, equipment and friendly activity improved team win Brier from .190718 to .169757. Additional movement and individualized sound estimates did not consistently improve that win forecast.

- FaZe vs MOUZ, Overpass round 8 at 83.91 seconds. T5 fired eight ticks after the pause, hit the attacker at +.53 s and killed them at +.62 s while the ally still lived. CT won.
- G2 vs Vitality, Dust2 round 17 at 82.23 seconds. T2 had a 67% chance of shooting before the loss. The ally died at +.38 s. T2 fired at +.72 s and killed the attacker at +.91 s. T won. Check the angle at impact and again when T2 fired. Was a shot available while both were alive?

## Yarn · Did the angle just open?

[Open the timing replay](../../outputs/chimera16/dueldesk_local/yarn.html) after yarnview16 and yarndeck16. Scrub the friendly paths, select an eight-tick window and advance by 125 ms while eligible. Reveal marks the qualifying shot in white. The alternate lists use separate forecasts for broader windows. Only the best-window list tests the exact gold bar.

[Matched situations](development/yarnview.csv) showed a timing difference after a teammate took gun damage. Compare 954 pairs across different rounds, matching the series, side, time since injury, teammate survival and weapon readiness, with limits on movement, health and cue differences. In both cases the observer had potential screen contact at the pause.

| First shot before taking gun damage or dying | Newly possible contact | Also possible 125 ms earlier |
|---|---:|---:|
| Within 125 ms | 12.4% | 37.2% |
| After 125 ms through 500 ms | 53.2% | 30.5% |
| Any time through two seconds | 76.8% | 76.5% |

The early difference was −24.8 percentage points [−29.8, −19.9]. The difference by two seconds was inconclusive. The estimates use view direction, map geometry, smoke and a flash mask. Two positive samples can involve different opponents. We cannot verify perception. At the first qualifying screen contact per round, history improved timing Brier .791916 to .766121 across 1,131 rounds with the overall shot probability held fixed. Older and reassigned observations also performed worse. The same history showed no reliable round-win gain.

[First calls per round](development/yarndeck.csv) cover 1,784 eligible rounds. Lists overlap. Times start at the pause and end at two seconds or round end.

| Target | Hits / calls | Misses | Forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|
| Exact 125 ms window | 382 / 1,050 | 668 | 35.6% | 36.4% | .16 s |
| Within 125 ms | 300 / 594 | 294 | 45.3% | 50.5% | .06 s |
| After 125 ms through .5 s | 519 / 1,076 | 557 | 48.5% | 48.2% | .23 s |
| After .5 s through 2 s | 260 / 854 | 594 | 32.3% | 30.4% | 1.08 s |
| Damage the attacker first | 279 / 750 | 471 | 37.0% | 37.2% | .25 s |

Demanding half a second of lead and calling the best later window at 5% gave just 36/850 exact matches. Use the short windows for replay analysis.

- Falcons vs MOUZ, Dust2 round 7 at 33.06 seconds. CT5 fired at tick 9 and hit the attacker at tick 16. Both fell inside the predicted 9–16 tick window. T won.
- FURIA vs NAVI, Mirage round 13 at 31.06 seconds. CT3 fired at tick 22. The 9–16 tick window missed, while the broader half-second call matched. CT won.
- FURIA vs MOUZ, Mirage round 11 at 59.86 seconds. The forecast gave T5 a 53% chance of shooting within eight ticks. The ally died at tick 13. T5 never fired. Check whether the weapon and angle offered a shot before the loss.

## Zephyr · Was the return shot available?

[Open the replay](../../outputs/chimera16/dueldesk_local/zephyr.html) after zephyrdeck16. Start at a possible screen contact after an ally takes gun damage. Check the friendly spacing and where you were already aiming. Select any of the 16 bars for the probability of firing in that window before taking gun damage or dying. Advance 125 ms to see how the forecast changes, or reveal the outcome. The replay assumes shared friendly observations and shows no opposing positions.

[First calls per round](development/zephyrdeck.csv) cover 1,131 eligible rounds. Lists overlap. A trade requires the original attacker to kill the ally, then the observer to kill that attacker after the pause and within two seconds of the ally's death. The hit-back target requires gun damage to the original attacker before personal gun damage or death. Each forecast looks ahead two seconds or until round end.

| Target | Hits / calls | Misses | Mean forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|
| Exact 125 ms window | 438 / 975 | 537 | 44.0% | 44.9% | .16 s |
| Fire within 125 ms | 466 / 751 | 285 | 58.1% | 62.1% | .06 s |
| Fire after 125 ms through .5 s | 518 / 1,050 | 532 | 49.9% | 49.3% | .22 s |
| Trade | 152 / 420 | 268 | 38.4% | 36.2% | .45 s |
| Hit back | 204 / 413 | 209 | 51.5% | 49.4% | .19 s |

[Shared sight](development/zephyrview.csv) helps explain which target receives damage. In 81 matched pairs of situations with one possible opponent per player, return damage occurred 29 times with a shared target and six with distinct targets. The observer's possible contact was the actual attacker in 75 versus six. Damage to any opponent occurred 35 versus 39 times, and observer deaths were tied at 21. Shared sight tells us a lot about likely target identity. These data do not establish deliberate coordination. Visibility uses estimated view angles, map rays, smoke and flash fields.

- MOUZ vs Vitality, Nuke round 1 at 25.05 seconds. CT1's half-second forecast covered the shot 11 ticks later. Advancing eight ticks put the same shot just three ticks away. CT1 hit the attacker shortly before taking damage.
- Round 2 at 13.36 seconds. T5 missed the predicted 9–16 tick window and fired at tick 36. The trade landed at tick 90. CT won.
- Round 7 at 30.47 seconds. T4 fired in three ticks and hit the attacker at tick 12 but died at tick 22 without a trade. T won. Check whether the teammate had a line to continue the fight.

These short leads suit replay review. A shot only a few ticks away may already have been planned.

## Arbor · Which teammate can answer?

[Open the local replay](../../outputs/chimera16/dueldesk_local/arbor.html) and use **Compare eligible teammates** before revealing the result. Look first at which helper could shoot before taking damage. Then check whether the same helper hit the attacker or traded the loss. The injured ally and selected helper are the only two paths drawn. The model assumes shared friendly telemetry, including possible sight and nearby step cues. Actual hearing, attention and calls are unknown.

[First alerts](development/arbordeck.csv) span 1,783 eligible development rounds with at least two quiet helpers. Lists overlap. The two-second horizon begins at the pause and stops at round end. Shots can be aimed anywhere. The first return hit requires gun damage to the original attacker. Shots and return hits must precede personal gun damage and death, with a unique first helper. Trades require a kill within two seconds after the same attacker kills the ally.

| Call | Hits / calls | False alarms | Mean forecast | Observed | Median lead on hits | Hits with ≥1 s |
|---|---:|---:|---:|---:|---:|---:|
| Shooter | 830 / 1,246 | 416 | 63.3% | 66.6% | .24 s | 66 |
| Shooter and timing interval | 527 / 1,044 | 517 | 42.9% | 50.5% | .20 s | 0 |
| First return hit | 335 / 1,119 | 784 | 27.4% | 29.9% | .33 s | 36 |
| Trade | 215 / 1,085 | 870 | 17.7% | 19.8% | .75 s | 85 |

The timing calls underestimated how often they would match. Even the trade calls missed four times in five. Use these as replay prompts. Many shots were already only a few ticks away.

- Falcons vs The MongolZ, Mirage round 10 at 39.28 seconds. T3 fired one tick later and took damage on tick seven. T3 hit the attacker on tick 13. The shooter forecast matched, but the return hit came too late to qualify. T3 died and T won.
- Monte vs paiN, Dust2 round 12 at 28.44 seconds. T4 fired, landed the first return hit and completed the trade in three ticks. With that little lead, check whether T4 was already holding the angle.
- FaZe vs MOUZ, Ancient round 10 at 66.55 seconds. T5 had the highest trade forecast at 57%. T5 took damage 13 ticks later. T4 was first to fire a qualifying shot at tick 92 and hit the attacker at tick 105. No trade followed. T won.

[Cover review](development/arborview.csv) adds a question for the injured player. When contact disappeared, had the player moved behind a wall relative to the last observed position? Among 518 episodes with unchanged rosters and lost contact, 54 of 241 players behind estimated cover died within two seconds, compared with 105 of 277 with a line still open. Team wins were 44.8% and 45.5%. An opponent might have moved too. Check the player's own view before crediting a save.

## Birch · Will a teammate be able to trade?

[Open the local replay](../../outputs/chimera16/dueldesk_local/birch.html). Start in the injured player's view. Check the friendly paths and compare the five outcomes. Advance one eighth of a second to refresh the forecast when eligible. A trade requires a surviving teammate to kill your killer within two seconds of your death. The death forecast itself covers up to two seconds from pause. The teammate drawn may differ from the eventual responder.

[First calls](development/birchdeck.csv) cover 1,692 eligible rounds. Lists overlap. Lead on hits is measured to death, or to the end of observation for survival.

| Forecast | Hits / calls | Misses | Forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|
| Death without trade | 872 / 1,145 | 273 | 72.7% | 76.2% | .17 s |
| Death after .5 s through 2 s | 229 / 1,050 | 821 | 23.1% | 21.8% | .95 s |
| Death followed by trade | 202 / 612 | 410 | 29.9% | 33.0% | .19 s |
| Survive window | 990 / 1,130 | 140 | 90.0% | 87.6% | 2 s |

Only 119 untraded hits had more than half a second of lead. The delayed list gained time but 309 players died too early. The lists work best for replay review. A high score can be overconfident.

- PARIVISION vs Vitality, Mirage round 7 at 70.36 seconds. T3 appeared aligned with T2's last possible contact. T2 died after 12 ticks and a trade followed five ticks later. T won.
- G2 vs NAVI, Dust2 round 8 at 67.03 seconds. T5 appeared aligned too. T1 died after 15 ticks without a trade. T won. Check the timing and weapon state before blaming the teammate.
- MOUZ vs Spirit, Nuke round 17 at 55.05 seconds. At 3 HP, CT3's forecast for dying untraded dropped from 93% to 26% over eight ticks. CT3 survived the next two seconds. T won.

[Movement review](development/birchview.csv) compares projections toward and away from a wall relative to the last visible pose. With possible contact, motion of at least 60 units per second and both paths plausibly open for 16 ticks, two-second death rates were 44.3% toward cover versus 57.4% away. Delayed deaths were 14.5% in both groups. The difference appeared early. Team-win differences remain uncertain. These sampled lines cannot tell us what either player perceived or what another move would have achieved.

## Cedar · Who can trade after the first loss?

[Open the local replay](../../outputs/chimera16/dueldesk_local/cedar.html) and compare living teammates before revealing the outcome. Pause on the first eighth-second grid point after a friendly gun death, measured from the original injury. The killer is still alive. Check the selected player's weapon, flash state, movement and turn relative to the teammate's last living position. Was there time to cover the same angle? Use the demo to check obstructions. A player can shoot quickly without landing the necessary shot.

- In FaZe versus Natus Vincere on Nuke, round 12 at 34.36 seconds, T4 had an 81% estimate, traded six ticks later and survived the window. CT still won.
- In G2 versus Spirit on Mirage, round 7 at 35.36 seconds, CT4 had a 69% estimate and fired one tick later. CT4 died after 82 ticks without trading. T won.
- In Falcons versus MOUZ on Dust2, round 6 at 61.19 seconds, CT2 fired after 10 ticks but traded after 109. The longer interval makes this a useful clip to inspect for a second opportunity.

[First calls](development/cedardeck.csv) take at most one per round in each list. At 40%, 285 of 1,778 eligible rounds triggered. The named teammate traded in 146, another did in 26 and nobody did in 113. The observed 51.2% [46.4%, 55.8%] compares with a mean forecast of 49.3%. Median lead was 0.30 seconds on hits. The later-trade list gave 1.01 seconds but missed 813 of 987 calls. These are prompts for review. Never treat a high score as a command to swing.

[Trade tests](development/cedarview.csv) cover 7,896 pauses and 22,663 living teammates. Brier for who trades or no trade fell from .22627 to .20784 [.01471, .02201 gain]. Among 1,017 actual trades with multiple options, the conditional model chose correctly 76.7% of the time versus 70.8% for nearest. That retrospective comparison excludes all cases with no trade. Updating 16 ticks later helped on still-eligible cases, mostly through aim. Swapping or delaying sound estimates made little reliable difference. Anonymous step marks and modeled sight through smoke and flash are demo estimates. We cannot know what someone noticed or what their team communicated. The spectator forecasts of pressure and site coverage are excluded from the player display.

## Aspen · Can you get back to cover after a trade?

[Open the local replay](../../outputs/chimera16/dueldesk_local/aspen.html) and select **Traded back**. Compare the teammates before revealing results. Follow the selected player's route to the first shot, then check where they could have stopped exposing themselves. Only friendly traces and estimates available by the pause appear in the prompt. Use the full demo for walls, elevation, weapon timing and what the player could actually see.

**Start the survival clock at the trade.** Among 1,093 actual traders, counting deaths only until two seconds after the original loss made late traders look safer, 7.7% versus 11.0%. Following each trader for two seconds from their own kill or to round end reversed the comparison to 16.8% versus 12.8%. Late means more than half a second after the pause. The timing groups differ in other ways too.

- The MongolZ versus Vitality, Mirage round 14 at 68.41 seconds. CT5 traded 70 ticks after the pause and died 62 ticks later. The original deadline would have missed the death. Check whether the player could disengage during that second.
- Falcons versus Vitality, Mirage round 4 at 66.27 seconds. CT2 traded after five ticks, took gun damage nine ticks after that and died 28 ticks after the trade. Look for cover available before committing.
- Falcons versus FURIA, Mirage round 9 at 28.28 seconds. T1 fired after seven ticks and died after 30 without trading. The 26.5% trade-back forecast missed because the first kill never happened.

[Step tests](development/aspenview.csv) use the last eight ticks through the pause. Among 1,027 actual traders who had at least two opponents alive, 34 of 115 with a possible step within 1,100 units were killed in return versus 134 of 912 without one. A 700-unit probe improved conditional Brier from .13355 to .13145 and beat both a previous-bin and a teammate control. Only 54 actual traders had that closer cue. The radius was selected after several comparisons. Demo messages and distance cannot establish audibility or awareness.

[First alerts](development/aspendeck.csv) include teammates who never trade. The 8% trade-back threshold selected 187 of 1,778 eligible rounds. Just 16 matched, 8.6% [5.0%, 12.7%] against a mean prediction of 10.9%. Median time on matches was 0.49 seconds to the trade and 1.49 to the death. Six of 32 selected alerts with the closer step matched. Recent gunfire gave 9 of 114 versus 7 of 73 without that signal. With 171 false alerts, use this to find clips for discussion. The trade-and-live list matched 129 of 273, with 0.30 seconds of median lead. A successful trade alone does not guarantee the round.

## Rowan · What happens to the shooter next?

[Open the local replay](../../outputs/chimera16/dueldesk_local/rowan.html) and select **Later hit**. Pause on the shooter just after a gun kill. Compare their position with the nearest living teammate. Could they break contact without leaving the teammate exposed? Use **Compare step evidence** to see how the estimate changes when the extra personal step history is omitted. Both versions include friendly signals and gunfire. Only the shooter and a living teammate are drawn.

- G2 versus MOUZ, Inferno round 2 at 52.27 seconds. The estimate rose from 31% to 58%. The shooter dealt damage 11 ticks after the pause and took a hit after 114 ticks, surviving the two seconds. T won.
- B8 versus MIBR, Ancient round 5 at 43.95 seconds. The later-hit score was 61%, but the first hit came after just nine ticks. The shooter died after 100 ticks. An early hit counts as a miss for this drill.

[First calls](development/rowandeck.csv) select one pause per round in each list. At 30%, the later-hit list selected 359 of 1,778 eligible rounds. It matched 120 and missed 239. Observed frequency was 33.4% [29.3%, 37.5%] on a mean forecast of 36.5%. Median lead on matches was 1.18 seconds. The broader hit list matched 341 of 521 with just 0.30 seconds of median lead. Killed in return matched 201 of 424. Even very high clipped scores can miss.

[Across 7,896 pauses](development/rowanview.csv), adding personal step estimates improved two-second injury Brier from .14755 to .14460. Predicting injury first and then death conditional on injury improved return-kill Brier from .10895 to .10796. Older step history alone came close to the full forecast.

A possible step inside 700 units coincided with hits in 44.7% of cases versus 21.0% without one. A separate spectator audit matched 447 pairs on hidden nearby threats, distance, density and obstructions. The contrast shrank to 44.7% versus 43.0%, with no clear difference in turn or fire response. Hidden geometry was excluded from the player estimates. Treat the step as a clue about nearby activity. The demo does not establish whether anyone heard it, reacted to it or could have avoided damage.

## Linden · Did your move actually break the angle?

[Open the local replay](../../outputs/chimera16/dueldesk_local/linden.html) and alternate **Line still open** with **Line broken**. Scrub to the first pause after the kill. A second opponent may have been visible then. At the update there is no estimated visual contact and no opposing death on the feed since the pause. Check the ray to the old contact point. Could you hold a useful angle while cutting that line? Only friendly traces appear. The ray concerns a past point and says nothing about anyone's present location.

- FaZe versus MOUZ, Nuke round 7 at 73.14 seconds. CT1 had 45 HP and the line remained open. The incoming hit estimate rose from 62% to 77%. CT1 fired and took a hit two ticks later, died after eight ticks and CT won.
- G2 versus Natus Vincere, Dust2 round 15 at 18.69 seconds. T2 kept the line open with 49 HP. The estimate fell from 70% to 52%. T2 fired after two ticks and survived without a hit. T won.
- Astralis versus The MongolZ, Ancient round 4 at 13.25 seconds. CT3 broke the line. The estimate was still 66%. CT3 fired after five ticks, took a hit after 18 and survived the window. CT won.

[First calls per round](development/lindendeck.csv) from 1,777 eligible rounds use the update 32 ticks after the first pause, or 24 where the grid lacks that sample. Forecasts end at the first pause plus two seconds or round end. A return kill requires a firearm death to a rival alive through the same tick. Each list is separate.

| List | Matches | Misses | Mean forecast | Median lead on matches | Over 0.5s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gun hit at 50% | 330/495 | 165 | 66.6% | .17s | 66 |
| Return kill at 40% | 155/300 | 145 | 55.8% | .27s | 45 |
| Line still open | 28/51 | 23 | 35.8% | .30s | 10 |
| Line broken | 18/72 | 54 | 25.3% | .59s | 11 |

The open-line group was underpredicted. Its hit rate was 54.9% [42%, 68%]. Across 45 pairs matched on movement, firing and context, 12 shooters who broke the line took damage versus 24 who kept it open. They also dealt damage less often, 10 versus 20. Differences in death and round wins remained uncertain. This is a review prompt about a tradeoff. It cannot establish what a player should have done.

[Across 7,518 updates](development/lindenview.csv), the hit score improved from .13011 to .11358 on the same surviving players. Movement alone improved it by only .00012. New health, roster and activity information gained .00668 and updated estimated sight over events and motion gained .00918. Return-kill Brier fell from .09030 to .08090. Replacing personal sound estimates with a teammate's cost .00115 [.00049, .00180]. The full update gave an uncertain .00073 win improvement. Shared friendly information is assumed. The demo cannot establish perception or intent. Most matched calls leave little time to act.

## Juniper · Who can take the second fight?

[Open the local replay](../../outputs/chimera16/dueldesk_local/juniper.html) and select **Shared sight**. Pause one to eight ticks after a gun kill. Could your teammate cover the next contact? Check the gap and both aim directions. **Find a similar play** jumps to a different series using only movement, health, sight, roster and cues at pause. This follows the idea of reviewing related game states in [ggViz](https://arxiv.org/abs/2107.06495). Our matching can cross maps. Only friendly traces appear.

- Falcons versus PARIVISION, Dust2 round 14 at 54.14 seconds. An ally hit the second contact after 27 ticks. T4 followed after 47 ticks and survived without taking a hit. Another teammate landed the first hit, so the highlighted ally was only one candidate.
- Astralis versus The MongolZ, Ancient round 13 at 16.94 seconds. The model gave an 89% chance of help. CT1 hit the contact after 33 ticks and took a hit after 86. No teammate hit that contact within the window. CT won.

[First cases per round](development/juniperdeck.csv) use the next two seconds or round end. Shared sight identified 53 of 486 rounds with a second possible visual contact. Teammates hit that contact in 32, with 21 misses, against 53.8% predicted. Median lead was .38 seconds. The 50% incoming alert matched 220 of 327 with .18 seconds of lead. Late hit, requiring the first injury after half a second, matched 200 of 659 across 1,778 eligible rounds with 1.07 seconds of lead. First hit asks whether you damage the contact at ticks 17–64 before taking damage or an ally hitting that contact. It matched 48 of 198 against 30.1% predicted.

[Separate demo audit](development/juniperview.csv) across 594 estimated second contacts found that coarse facing direction improved half-second injury Brier from .21714 to .18886. On 114 newly visible contacts the gain was uncertain. Demo orientation may differ from what a player can read on screen. It stays out of the drills. In 52 matched pairs with and without potential shared sight, allies hit the contact 31 versus eight times. Both groups won 39 rounds. Visibility, sound and facing are estimates. These examples cannot establish communication, intention or causal effects.

## Maple · Can you cover the teammate who just took a hit?

Open the [local replay](../../outputs/chimera16/dueldesk_local/maple.html) and pause before revealing the result. Check which angle the helper can hold, whether the hurt teammate can disengage behind cover and how quickly the helper could return fire. Compare a similar play from another series. Friendly paths and estimated contact cues are available at the pause. The drill omits rival orientation and hidden enemy positions. A sound marker cannot tell us what a player heard.

The [review set](development/mapledeck.csv) checks 5,507 pauses every eight ticks through the first second after the injury. The helper has yet to fire or take gun damage since the injury. Follow the estimated visible contact closest to the crosshair. Each list takes its first qualifying pause per round. Lists overlap. Follow through two seconds or round end, at 64 ticks per second. There is no requirement that the helper survives the forecast window to enter the sample.

| Question and threshold | Called / eligible | Hits | Misses | Forecast / observed | Median lead on hits | Hits over 0.5 s early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exchange ≥35% | 676 / 1,131 | 281 | 395 | 43.7% / 41.6% | .469 s | 127 |
| Later exchange ≥20% | 318 / 1,131 | 62 | 256 | 25.1% / 19.5% | .945 s | 62 |
| Who takes the hit ≥40% | 694 / 937 | 358 | 336 | 50.8% / 51.6% | .156 s | 39 |
| Clean hit ≥40% | 401 / 1,131 | 155 | 246 | 43.9% / 38.7% | .156 s | 19 |

An exchange requires the contact to be involved in the helper's first incoming or outgoing gun damage after tick 16 with no helper shot through tick 8. The later version waits beyond tick 32 with no shot through tick 16. A clean hit requires dealing gun damage to the contact and surviving without taking gun damage. The recipient question asks which teammate the contact damages first, allowing neither or a tie.

- FaZe–MOUZ, Overpass round 19 at 31.83 s. With T2 and T3 in contention, T3 was the 83.1% pick and took damage seven ticks later. CT won. Rewind before the injury to see where cover was still available.
- NAVI–Spirit, Dust2 round 14 at 86.81 s. T1 was the 78.8% pick. T4 hit the contact at +19 ticks and took damage at +20. CT won. Compare the timing of the two friendly angles before deciding whether the helper could safely commit.

In a separate [spectator test](development/mapleview.csv) with both teammates alive, adding demo rival orientation improved three-way Brier from .58410 to .55654 over 3,599 pauses. The gain beyond 32 ticks was only .00013 [−.00094, .00120]. Most correct recipient calls arrive too late for a useful warning. The clips support offline review and cannot show that a different play would have won.

## Spruce · Helping before you see contact

Open the [local replay](../../outputs/chimera16/dueldesk_local/spruce.html) at a teammate's injury. Check which edge of cover the helper could reach, how much they would have to turn and whether both teammates can leave without crossing each other's angle. The diagram shows only the two friendly paths. The gold and blue bands show possible footsteps and gun reports in four eighths of a second. Compare the two forecasts, then reveal the result. Use the similar play button to compare spacing with a different sound pattern in another series.

The [development study](development/spruceview.csv) covers 27,616 helper opportunities. The teammate survived the initial impact. Helpers had no shot in the last half second and no estimated sight at ticks −16, −8 and 0. Later deaths and short rounds remain eligible. Friendly information and public rosters are assumed. Step and gun proxies use 1,100 and 2,000 units with possible friendly sources excluded. The inputs omit unseen enemy positions, orientation and attacker identity.

| First call per round | Calls / eligible | Hits | False alarms | Forecast / observed | Median lead on hits | Hits over 1 s early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any exchange ≥45% | 761 / 1,784 | 423 | 338 | 52.2% / 55.6% | .719 s | 131 |
| Later exchange ≥30% | 913 / 1,784 | 308 | 605 | 34.5% / 33.7% | 1.023 s | 156 |
| Answer the hit ≥25% | 116 / 1,784 | 45 | 71 | 27.9% / 38.8% | .547 s | 11 |
| Sight opens ≥25% | 148 / 1,784 | 42 | 106 | 28.0% / 28.4% | .500 s | 0 |

The [lists](development/sprucedeck.csv) overlap. Follow the helper through two seconds or round end. Exchange means dealing or taking opposing gun damage. Later requires the first exchange after tick 32 and no shot through tick 16. Answer requires hitting the original attacker before taking damage. Sight opens requires the first sampled view on ticks 24–64 by the first shot or incoming hit. Sight checks run every eight ticks. There are 64 ticks per second.

- NAVI–Spirit on Dust2, round 21 at 83.42 s. T3 had 54 HP as T1 took damage. The later exchange estimate rose from 38.8% without sound inputs to 49.7% with them. T1 died at +25. T3 took a hit at +91, fired at +100 and died at +116. T won. Rewind to check whether a useful line was available before T1 fell.
- MOUZ–Vitality on Dust2, round 8 at 22.78 s. T2 also had both sound markers after T1 took damage. The later exchange forecast rose from 37.6% to 44.3%. T2 neither fired nor exchanged damage in the window. T won. A nearby sound alone is a poor reason to swing.

Adding anonymous sounds reduced contact Brier from .091489 to .090665 [.000500, .001159 gain]. Using the helper's own cue history beat another teammate's by .000454. Across 369 pairs of comparable helpers at the same injury, those with recent step markers exchanged damage 20.6% of the time versus 11.9% without. They were still 38 units closer on average. Differences in turning were already visible before impact. Among 8,455 injuries with multiple choices, the selected helper exchanged damage 24.08% of the time with sound and 24.23% without. The result supports reviewing a risky moment. It cannot establish who heard a cue or whether a particular response would win.

## Beech · Can you trade and get back to cover?

Open the [local replay](../../outputs/chimera16/dueldesk_local/beech.html) one to eight ticks after a teammate dies. Scrub the friendly paths. Check the angle you would have to cross, when support could arrive and where you could stop after one shot. The replay assumes shared friendly information, including the fallen player's last possible view. It hides enemy positions. No estimated sight in the last three samples and no gunfire from the helper over 24 ticks are required. Gold and blue marks are possible steps and gun reports. Perception remains unknown.

The [alert lists](development/beechdeck.csv) take their first qualifying call in each of 1,778 eligible rounds. Follow until two seconds after the death or round end. Lists overlap. A trade requires killing the original killer with a gun and living through that tick. Later exchange requires first gun damage taken or dealt beyond tick 32 with no shot through tick 16. Delays start at the pause. For trade and live, lead measures time to the trade.

| Call | Hits / calls | Misses | Forecast / observed | Median lead on hits | Hits over .5s before first shot or damage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fire then die without trade ≥15% | 125 / 591 | 466 | 20.4% / 21.2% | 1.00 s | 62 |
| Trade ≥20% | 116 / 384 | 268 | 28.4% / 30.2% | .76 s | 41 |
| Trade and live ≥20% | 83 / 300 | 217 | 27.1% / 27.7% | .72 s | 29 |
| Later exchange ≥30% | 354 / 864 | 510 | 36.6% / 41.0% | .98 s | 315 |

In [20,401 helper situations](development/beechview.csv), predicting the chance of firing and then what followed improved three-way Brier for surviving trade, firing then dying without trading, or neither from .10526 to .10370 [.00119, .00195 gain]. The first case per round improved .21236 to .20914. Personal sound proxies improved contact Brier from .09617 with team counts to .09525. Their gain for predicting who fired then died was uncertain.

Compare two Monte–paiN Dust2 pauses. In round 3 at 26.83s, CT4's estimated chance of trading and surviving was 26.2%. CT4 fired at +48, hit the killer at +54 and traded at +67, surviving a CT win. In round 18 at 34.59s, CT5 had a 45.8% chance of firing then dying without a trade. CT5 took damage at +21, fired at +48 and died at +52. T won. Both helpers fired after the same delay. Check when each was first exposed.

The helper's team won 330/613 after a surviving trade, 14/54 after a trade followed by death and 95/664 after firing then dying without trading. Only 382 of those 664 exchanged gun damage with the original killer. A shot may belong to another fight. The estimates cannot establish an attempted trade or whether pushing would have been better.

## Alder · Can you shoot before you take damage?

Open the [local drill](../../outputs/chimera16/dueldesk_local/alder.html) and pause just after a teammate falls. Scrub back to see how your aim and spacing changed. Where is the first place you would have to cross an exposed angle? Could you stop there, take one shot and get out? Reveal the result and check which happened first, your shot or taking damage. The display shows friendly paths and anonymous estimates of possible footsteps and shots. It assumes teammates share their information, including the victim’s last estimated view. It cannot establish what anyone perceived.

[Four lists](development/alderdeck.csv) take their first qualifying call in each of 1,778 eligible rounds. No personal shot for 24 ticks or estimated sight at any of three samples. Lists overlap. Lead is time to the named event on hits. For the last list, measure to death. A trade must kill the original killer by firearm. Follow the helper until two seconds after the teammate’s death or round end.

| Call | Hits / calls | False alarms | Forecast / observed | Median lead | Hits over .5s before first shot or damage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Take gun damage before firing ≥15% | 115 / 595 | 480 | 18.5% / 19.3% | .45 s | 57 |
| Gun damage with the same opponent ≥40% | 321 / 591 | 270 | 52.9% / 54.3% | .59 s | 136 |
| Trade and live ≥20% | 104 / 342 | 238 | 27.5% / 30.4% | .75 s | 40 |
| Same opponent involved, die without trading ≥15% | 113 / 575 | 462 | 22.0% / 19.7% | .84 s | 45 |

The first bar uses a model of shot timing. The second combines separate estimates for firing and staying silent. The last two estimate any damage exchange, whether the original killer is involved and then the outcome. These forecasts can disagree. Check two Falcons rounds at 64 ticks per second.

- Against NAVI on Inferno, round 9 at 27.75 s. T3 took damage at +37, fired at +39 and traded at +72. T3 survived the window but CT won.
- Against Vitality on Anubis, round 5 at 22.77 s. T4 had 16 HP, fired first at +46, hit the killer at +65 and died at +70. T won. Compare how long each helper had to move after the first shot.
- A false alarm in FaZe–NAVI on Mirage, round 27 at 67.39 s. T5 had step and gun markers in all three bins and an 86.7% estimated chance of damage involving the original killer. T5 took no gun damage and never shot during the window.

[Projected sightlines](development/cedarviewlink.csv) are useful for finding review moments. Start with nine points across the fallen teammate’s last estimated line of sight. In 215 matched pairs with all lines blocked, projecting at least one opening in a quarter second corresponded to 27.4% contact with the killer versus 14.4%. Both surviving trades and linked deaths without trading rose by 3.7 percentage points. The opening group was faster, closer and better aligned. The contact difference shrank to 7.4 points [−1.5, 17.1] in 148 tighter pairs. Use this to review exposure. It gives no clear reason to push.

## Sumac · Can the second player reach the fight?

In the [local replay](../../outputs/chimera16/dueldesk_local/sumac.html), follow your gold track, the green partner and the fallen ally in pale blue. Pause one to eight ticks after the loss. Check how far you would have to move to cover the same angle. You have no recent personal shot or estimated sight. The pulse diagram shows your possible steps and gun reports from others. Compare both players’ cues before revealing the outcome. The drill assumes shared friendly telemetry. It cannot establish hearing, communication or intent.

Contact means taking or dealing firearm damage involving the original killer. The window ends two seconds after the death or at round end. The [four lists](development/sumacdeck.csv) each take their first qualifying call per round among 1,778 eligible rounds. Lead measures time from the pause to your named event on hits. The final column starts at the partner’s contact.

| Call | Hits / calls | False alarms | Forecast / observed | Median lead | Median gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Your first shot follows partner contact ≥20% | 62 / 208 | 146 | 27.0% / 29.8% | 1.01 s | .59 s |
| Both make contact, partner first ≥10% | 49 / 264 | 215 | 16.8% / 18.6% | 1.00 s | .58 s |
| You trade after partner contact ≥4% | 33 / 419 | 386 | 6.4% / 7.9% | 1.11 s | .59 s |
| Partner also dies before your trade ≥3% | 6 / 150 | 144 | 4.3% / 4.0% | 1.09 s | .91 s |

Compare round 15 on Dust2 in two series. At 24.05 s in Falcons–MOUZ, T2 took damage and died at +28 ticks. T4 fired at +64, hit the killer at +90 and survived without a trade. T won. At 21.61 s in The MongolZ–Vitality, T5 took damage at +26 and died at +43. T4 took damage at +61, traded at +63 and survived. CT won. The two T4s fired a tick apart relative to the pause. Check what happened before the shot. For a false alarm see Falcons–FURIA on Mirage, round 21 at 77.69 s. T4 traded at +29 before T2 ever made contact despite a 52.8% forecast for both.

The [pair study](development/sumacview.csv) found 268 cases where the first helper died to the same killer within one second and both another ally and the killer were still alive. During the next second or until round end, 120 teams fired, 80 exchanged gun damage with that killer, 56 damaged the killer and 25 traded [5.9%, 12.9%]. The shot could be unrelated. Matching on individual risk and geometry left only 27 versus 26 follow-up shots in 205 pairs with and without projected overlap. Both groups traded three times. Treat the forecasts as prompts to review spacing. They cannot establish an advantage from following.

## Ebony · What changed in a quarter second?

Open the [local replay](../../outputs/chimera16/dueldesk_local/ebony.html). Scrub from frame three to five. Your ally has fallen. Watch how your heading changes and check whether another teammate fires. Before revealing the outcome, identify cover you could reach after a shot. The gold and blue bars estimate possible footsteps and gunfire. The drill assumes shared friendly information. The demo cannot establish hearing or intent.

[Each list](development/ebonydeck.csv) takes the first call per round. Lead is measured from the updated pause on hits. Contact means gun damage dealt or taken involving the same opponent. Later contact requires over half a second to contact and a quarter second without a shot or damage exchange. The window ends two seconds after the teammate dies or at round end.

| Call | Calls / eligible rounds | Hits | False alarms | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same opponent ≥40% | 352 / 1,777 | 201 | 151 | 49.8% / 57.1% | .48 s |
| Later contact ≥20% | 719 / 1,777 | 182 | 537 | 24.9% / 25.3% | .88 s |
| Trade ≥20% | 250 / 1,777 | 75 | 175 | 25.3% / 30.0% | .70 s |
| Fire after another helper fires ≥50% | 78 / 714 | 45 | 33 | 57.2% / 57.7% | .75 s |

Compare round 5 on Inferno at 64 ticks per second. In Aurora–FURIA at 85.84 s, the later-contact forecast for CT1 rose from 20.8% to 37.4%. CT1 fired at +72, traded at +79 and survived. CT won. In Falcons–Vitality at 69.78 s, the same estimate for T1 rose from 17.3% to 50.7%. T1 hit someone else at +34 and died at +47. CT won. Both forecasts compare earlier and updated inputs for the remaining time. The models also differ. Use the change to locate moments to review. It cannot tell you whether swinging was best.

## Teak · Through the smoke

The [spectator replay](../../outputs/chimera16/dueldesk_local/teak.html) shows both sides, including hidden positions. Use it only for offline commentary. Scrub back two seconds and compare the arrows with the 3D aim errors. Watch which crosshair settles first. Check for a different fight before revealing whether these two opponents exchanged gun damage within three seconds.

| First call per round | Calls / eligible | Hits | Misses | Forecast / observed | Median lead | Hits with ≥1 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair ≥50% | 295 / 891 | 192 | 103 | 69.5% / 65.1% | .44 s | 55 |
| Neither fired in two seconds, ≥50% | 123 / 648 | 80 | 43 | 64.1% / 65.0% | .91 s | 37 |
| Quiet, smoke 18 to under 20 s, any score | 51 / 51 | 30 | 21 | 47.8% / 58.8% | 1.84 s | 21 |
| Recent fire, ≥50% | 201 / 458 | 128 | 73 | 72.3% / 63.7% | .23 s | 24 |

The [lists](development/teakdeck.csv) overlap. The narrow age range was chosen after inspection. Only 33 of the 295 general calls gave at least a second and preceded any other pairing’s gun damage. Treat these as replay prompts. For a player-facing drill use Ebony’s friendly tracks.

- FURIA–Vitality, Overpass round 11 at 80 s. The smoke was 18.14 s old. Neither had fired recently. T4 hit CT5 for 23 HP at +1.97 s. CT5 answered for 27 at +2.78 s. CT won.
- MOUZ–Spirit, Mirage round 4 at 75 s. CT3 hit T3 at +1.22 s and killed T3 at +1.52 s. Both aim errors had increased during the prior second.
- FaZe–MOUZ, Ancient round 20 at 30 s. Both crosshairs moved closer to the opposing torso. Even with a 79% estimate, T3 and CT1 exchanged no gun damage. A crossing alone gives no proof either player saw the other.

## Balsa · Who gets the next kill?

Open the [ten-player spectator replay](../../outputs/chimera16/dueldesk_local/balsa.html). The rings mark the injured player and original shooter. Scrub from the hit to the pause eight ticks later. Watch for a teammate already facing the fight. Check which player the model expects to fire, then reveal the next two seconds. Everyone’s position is shown. Keep this view out of player advice.

The [four lists](development/balsadeck.csv) start at the same 1,218 first eligible 5v5 pauses. Only the next death counts. The teammate list overlaps the third-player list. A correct call may arrive too late for commentary.

| Call | Hits / calls | Misses | Forecast / observed | Median lead | Hits over 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shooter kills injured player ≥50% | 312 / 445 | 133 | 70.1% / 70.1% | .19 s | 5 |
| Injured player kills shooter ≥25% | 72 / 191 | 119 | 42.2% / 37.7% | .23 s | 2 |
| Teammate kills shooter ≥10% | 23 / 108 | 85 | 19.4% / 21.3% | .34 s | 2 |
| A third player is involved ≥25% | 127 / 300 | 173 | 45.2% / 42.3% | .58 s | 35 |

- B8–MIBR, Ancient round 20 at 10.45 s. T2 killed CT2 at +.77 s. CT3 traded at +.98 s. T won. Watch CT3 as the first fight develops.
- FaZe–NAVI, Mirage round 12 at 28.48 s. T5 killed CT3 at +1.00 s after CT3 hit T1. CT2 killed T3 at +1.33 s. CT won. A teammate answered the hit and the advantage disappeared elsewhere.
- NAVI–Spirit, Ancient round 11 at 16.70 s. T1 had an 88.9% forecast to finish CT3. Nobody died within two seconds. CT won.

For a player-facing alternative, review [friendly information only](development/balsaview.csv). Among 6,478 quiet helpers 16 ticks after an injury, projecting movement toward an ally’s last estimated sightline improved counterhit Brier by an uncertain .000140. At 10%, only 63/398 calls matched and 12 gave over one second of warning. Review whether the nearest teammate could cover the injured player. There is no clear evidence that moving toward this line improves survival.

## Iroko · Can a teammate trade?

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/iroko.html). The rings mark the most likely first kill. Follow the other players during the preceding second. Look for a second angle that survives the first duel. The named trader and the named first kill are separate predictions. Use the comparison button to find a similar duel from another series, then reveal what happened. The view includes hidden opponents and belongs in offline spectator review only.

Each [review list](development/irokodeck.csv) takes the first qualifying pause per round from 1,811 rounds. Lists overlap. Lead is measured to the first death on hits. The window ends three seconds from the pause.

| Forecast | Hits / calls | Misses | Predicted / observed | Median lead | Hits with ≥1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trade ≥10% | 168 / 878 | 710 | 19.6% / 19.1% | .52 s | 31 |
| Named trader ≥6% | 85 / 643 | 558 | 12.8% / 13.2% | .33 s | 9 |
| Named first kill ≥40% | 527 / 987 | 460 | 59.2% / 53.4% | .38 s | 75 |
| First death after 1 s and by 3 s ≥35% | 383 / 893 | 510 | 42.9% / 42.9% | 1.66 s | 383 |

Of 168 correct trade calls, 126 came at least a second before the return kill. Only 31 gave that much time before the initial death. The low thresholds surface clips to study. They would generate too many false alarms for a live call.

- NAVI–PARIVISION, Inferno round 12 at 20 s. CT2 took T2 at +1.30 s. T1 answered at +1.78 s and survived the window. T won. Rewind to check T1’s angle before T2 fell.
- PARIVISION–Spirit, Ancient round 7 at 30 s. The trade estimate was 70.5%. T3 killed CT4, then T4 killed CT3. CT2 traded T4 at +1.58 s. T3 escaped the window. The forecast missed because the response came against the second killer.
- PARIVISION–Vitality, Inferno round 22 at 85 s. The model gave T2 a 50.1% chance to trade. T2 opened the fight and took three kills without a teammate falling. Being ready to fight can look like being ready to trade.

### Player review using friendly information

After an estimated footstep, check your spacing and whether a teammate could cover your next move. In the [friendly-only test](development/irokoview.csv), first calls at 25% covered 202 of 1,758 eligible rounds. There were 78 timely exchanges and 124 misses, with a mean forecast of 30.4% and an observed rate of 38.6%. On hits the median lead was 2.48 s to damage and 2.09 s to activity. The exercise assumes shared teammate information. Actual hearing, communication and the benefit of changing position are unknown.

## Jarrah · Watch the second angle

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/jarrah.html). Watch the players outside the rings. Which teammate could engage the first killer? Reveal the action and compare the first player exchanging damage with the one who finished the fight. Both teams are visible, including opponents who might be unseen. Keep this view for spectator review.

The [four lists](development/jarrahdeck.csv) overlap and take the first qualifying pause per round from 1,811 rounds. Lead is measured on hits. A named contact must match both the player and the damage direction.

| Call | Hits / calls | Misses | Predicted / observed | Median to first death | Median to target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Killer stopped ≥20% | 186 / 635 | 449 | 27.8% / 29.3% | .55 s | 1.95 s |
| Killer repeats ≥15% | 116 / 467 | 351 | 21.4% / 24.8% | .48 s | 2.13 s |
| Teammate deals first damage ≥12% | 89 / 510 | 421 | 18.9% / 17.5% | .33 s | 1.19 s |
| Teammate takes first damage ≥10% | 66 / 412 | 346 | 15.7% / 16.0% | .27 s | 1.37 s |

- NAVI–Spirit, Ancient round 23 at 50 s. T4 took CT5 at +1.05 s. CT3 landed the first answering damage at +2.11 s. CT4 finished T4 at +2.47 s. CT won.
- PARIVISION–Vitality, Inferno round 22 at 85 s. Despite a 60.8% stop forecast, T2 took three kills before CT2 answered at +4.28 s. Even a trade inside five seconds can come too late to prevent two more losses.

For friendly-only review, check who could support your next move after a shared footstep estimate. At 20%, partner alerts matched 49 of 203 timely damage exchanges, with 154 misses. The model predicted 24.2% against 24.1% observed. Median lead on hits was three seconds. These are prompts for reviewing spacing. A shared estimate cannot establish that either teammate heard anything.

## Kauri · From first damage to first kill

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/kauri.html). Before revealing the next three seconds, identify the likely first target. Check which teammates are already facing the same area. When the first kill differs from the opening damage, look for a second shooter or an unrelated fight. These diagrams expose both sides and belong in spectator review only.

Each [list](development/kaurideck.csv) takes the first qualifying pause in each of 1,811 rounds. Lists overlap. Lead measures time to the first exchange on correct calls. The rings mark the most likely opening pair. The other forecasts average over all possible pairs.

| Call | Hits / calls | Misses | Predicted / observed | Median lead | Hits with ≥1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact opening pair and direction ≥45% | 576 / 1,014 | 438 | 63.4% / 56.8% | .20 s | 29 |
| Opener takes the kill ≥60% | 473 / 705 | 232 | 69.3% / 67.1% | .22 s | 40 |
| Target reverses the fight ≥14% | 73 / 509 | 436 | 18.2% / 14.3% | .13 s | 5 |
| Different duel ≥12% | 71 / 452 | 381 | 16.3% / 15.7% | .20 s | 2 |

- MOUZ–Vitality, Dust2 round 16 at 95 s. T1 hit CT4 at +1.44 s. CT4 answered with a kill at +2.70 s. CT won. The reversal forecast was 24.3%.
- Aurora–The MongolZ, Mirage round 11 at 60 s. The model gave a 90.5% chance to the opener finishing the same duel. T1 hit CT3 at +.22 s, then T3 finished CT3 at +1.67 s. T won. The side was successful even though the individual forecast missed.
- MOUZ–Spirit, Dust2 round 2 at 75 s. T4 hit CT4, CT3 killed T1 and T2 traded CT3, all in .67 s. Follow the second duel when watching the replay.

For a friendly-only exercise, review who could cover the next exchange after a possible footstep. Of 413 first involvement alerts at 10%, 53 named a participant with the required lead. Of these, 35 dealt the first damage and 18 received it. Just 14 calls identified an opener whose team held the player-count advantage at both later checkpoints. Use the cue to review spacing without assuming who heard it or where an opponent was.

## Laurel · Read the next eight ticks

[Open the spectator firing replay](../../outputs/chimera16/dueldesk_local/laurel.html). Each player’s row shows their last three shot times and eight bars for the next 125 ms. The tallest bar is their likeliest firing tick inside the window. Compare it with the chance that they fire before everyone else. Scrub back to inspect aim and spacing. The rings indicate the leading forecast for the opening exchange over three seconds. This is an offline view of both sides, including unseen opponents.

Each [list](development/laureldeck.csv) takes its first call per round from 1,497 eligible rounds. Overlapping lists have different deadlines. Median lead is measured to each target on hits.

| Call | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Unique shooter by tick 8 ≥60% | 539 / 729 | 190 | 78.8% / 73.9% | .047 s |
| Opening gun damage by tick 8 ≥15% | 100 / 297 | 197 | 40.7% / 33.7% | .047 s |
| Opening pair by three seconds ≥35% | 204 / 410 | 206 | 54.3% / 49.8% | .25 s |
| First exchange after one second and by three ≥25% | 196 / 536 | 340 | 34.9% / 36.6% | 1.73 s |

- NAVI–Spirit, Dust2 round 26 at 35 s. T2 fired and hit CT2 on the next tick. CT2 fired four ticks later. T2 finished CT2 at +.33 s and T won.
- Astralis–FUT, Mirage round 11 at 75 s. A 98.0% forecast for CT2 firing first missed. Nobody shot within the eight ticks. Watch this alongside a correctly predicted burst.
- Aurora–PARIVISION, Dust2 round 3 at 60 s. T4 fired on the next tick. The forecast gave 79.2% to immediate damage, yet the first damage came from CT4 at +1.36 s. T4 then killed CT4. Shot timing, damage direction and duel outcome can diverge.

The short clocks are useful for slow-motion analysis. At normal speed, 47 ms leaves little room for commentary. For player review, use friendly damage reports to revisit whether another teammate could cover a withdrawal. The injury history mostly identifies danger already unfolding. It cannot establish that the player heard a cue or that moving would have changed the outcome.

## Meranti · Follow a trade for five seconds

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/meranti.html). Compare the two ringed players with the other eight slots. The rings are Kauri's most likely opening exchange. Each living player's row shows a chance of firing within three seconds and dying within five. The C4 badge marks possession at the pause. Win uses Meranti's neural roster and balance model. Use the diagrams for offline review of both teams. They include players the shooter may have no way of locating.

Each [list](development/merantideck.csv) takes its first qualifying pause from 1,811 rounds. A side gains when it loses fewer players over five seconds. It can still be behind. Lead is to the first death or the plant on successful calls. The lists overlap.

| Call | Hits / calls | Misses | Mean forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Named side gains ≥50% | 453 / 771 | 318 | 60.8% / 58.8% | .45 s |
| First death after one second and named side gains ≥30% | 223 / 626 | 403 | 34.5% / 35.6% | 2.22 s |
| Equal nonzero losses ≥15% | 177 / 823 | 646 | 20.8% / 21.5% | .66 s |
| Plant within 15 seconds ≥50% | 751 / 1,065 | 314 | 73.4% / 70.5% | 7.19 s |

- MOUZ–Spirit, Mirage round 28 at 25 s. CT1 kills T2 at +.34 s. T3 trades at +.91 s and dies at +1.39 s. T5 levels the exchange at +4.52 s. The plant follows at +7.88 s and T win. Pause on the trade and ask who can support T3 next.
- G2–Vitality, Dust2 round 10 at 60 s. CT1 hits T5 but dies to T5 at +.38 s. The 85.4% forecast that CT would gain misses. CT still win the round.
- FaZe–MOUZ, Nuke round 12 at 90 s. A 95.4% plant forecast misses. T2 kills CT4 at +1.45 s and T win without planting.

For commentary on the plant, hedge early calls. The route and support model caught 751 of 897 plants within its stated window. It gave 539 correct calls at least five seconds in advance. C4 timing alone caught 812, with 438 at least five seconds early. Of the route model's 314 misses, 114 planted later. For player review, use friendly positions and the known C4 state to ask whether the next teammate can cover the carrier or a withdrawal. A nearby step estimate alone is weak evidence that help is coming.

## Nyssa · Follow the second casualty

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/nyssa.html). Start with **Two sightlines**. Each row shows the player's shot forecast for three seconds, death forecast for five and chance of going down second. Check the number of opponents who might have a view of that player. The rings indicate Kauri's leading opening pair. Use **False alarms** to see when the player survives anyway. Compare loads a similar duel from a different series.

Each [list](development/nyssadeck.csv) starts with the first call per round from 1,811 rounds. Lists overlap. The model chooses the player before the outcome is known. Second requires a first death by three seconds and another by five. Lead is to the named casualty, the second if both are named, or to the plant. Carrier means the player holding C4 at the pause, including cases where they pass it on.

| First call | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Named player dies ≥60% | 676 / 893 | 217 | 74.0% / 75.7% | .47 s |
| Multiple possible sightlines, named player dies ≥50% | 126 / 166 | 40 | 76.0% / 75.9% | .43 s |
| Named second casualty ≥15% | 104 / 523 | 419 | 20.4% / 19.9% | 1.45 s |
| Both casualties in order ≥15% | 65 / 318 | 253 | 19.8% / 20.4% | 1.52 s |
| Carrier dies by five and no plant by fifteen ≥20% | 204 / 452 | 248 | 33.9% / 45.1% | 1.38 s |
| Plant within fifteen ≥50% | 764 / 1,070 | 306 | 73.1% / 71.4% | 7.19 s |

Only 3 of 65 correct ordered calls came a full second before the first death. With four misses in five, use those forecasts as questions during replay. The plant calls had 546 hits at least five seconds early. The carrier-loss forecast underestimated its event rate on first calls. The replay uses the original Nyssa sequence probabilities, before the separate count adjustment. Its plant and carrier calls come from the separate C4 model.

- G2–Vitality, Dust2 round 17 at 85 s. CT2 faces multiple possible lines. CT2 kills T2 at +.17 s, then T1 trades at +1.62 s. Winning the first exchange leaves CT2 exposed.
- MOUZ–Spirit, Nuke round 14 at 40 s. The forecast puts 64.4% on T5 then T4 falling. CT3 kills T5 at +.03 s and CT4 kills T4 at +.83 s. One team loses two players to different defenders.
- FaZe–MOUZ, Overpass round 17 at 95 s. The leading sequence has T4 then CT5 falling. CT5 instead kills both T4 and T5. The forecast picked the first casualty and missed the follow-up.

For player review, keep the opponent tracks hidden. Revisit whether the player's own view changed rapidly after the first hit and whether a teammate could cover a withdrawal. The friendly-view study found 31 hits from another attacker in 45 cases where the apparent contact changed, with only two correct warnings a second ahead. That is a slow-motion review cue. Neither an estimated sightline nor a sound radius establishes what the player noticed.

## Osier · How early was the warning?

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/osier.html). The diamond marks the player being scored. The other ring shows a possible opponent in the opening exchange. Scrub the last half-second and watch the incoming sightline counts change. Both teams are visible in this offline view. The outcome does not require a duel between the two ringed players.

Each [list](development/osierdeck.csv) takes its first qualifying pause per round across 1,811 rounds. Death calls require a death after one second and by five. Damage calls require the first personal firearm damage after one second and by three. Early events count as misses. Lead is the median time to the named event on hits. The last column counts hits with neither personal gunfire nor opposing gun damage dealt or taken through the first second.

| Call | Hits / calls | Misses | Forecast / observed | Lead | Quiet hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Death ≥35% | 268 / 641 | 373 | 40.9% / 41.8% | 2.22 s | 132 |
| Blended death ≥35% | 325 / 677 | 352 | 41.6% / 48.0% | 2.28 s | 150 |
| Death after step cue, no incoming line ≥30% | 254 / 668 | 414 | 36.7% / 38.0% | 2.35 s | 132 |
| First damage ≥30% | 230 / 670 | 440 | 35.2% / 34.3% | 1.90 s | 190 |
| Takes damage first ≥20% | 43 / 245 | 202 | 23.3% / 17.6% | 1.75 s | 33 |
| Deals damage first ≥20% | 66 / 265 | 199 | 23.1% / 24.9% | 1.69 s | 49 |

The blend underestimates delayed deaths on its first calls. In a [matched comparison](development/osierpolicy.csv), both forecasts nominated one player at the first pause either reached 35%. The blend got 359 of 814 correct vs 339. They picked different players 163 times. On those disagreements the blend got 79 vs 59 correct, but only 27 vs 28 with a quiet first second.

- Aurora–PARIVISION, Dust2 round 11 at 100 s. T3 fires after .27 s and dies after 2.52 s. The call gives more than two seconds to death but very little time before the first shot.
- PARIVISION–Vitality, Inferno round 5 at 70 s. CT3 fires at +1.16 s and falls to T3 at +2.14 s. CT lose two players in five seconds and still win.
- Aurora–PARIVISION, Dust2 round 3 at 50 s. The 61.2% T4 death forecast misses. T4 neither fires nor exchanges gun damage for three seconds. T5 kills CT2 instead.

For player review, ask what cover the player and nearby teammates could use from their own information. In the separate friendly-only test, the personal model made 191 first calls at 25% after recent possible step cues. It caught 71 qualifying exchanges, with 120 misses including 42 that started too early. The evidence is insufficient for a live instruction to move based on a step alone.

## Pecan · Before the first shot

[Open the offline spectator replay](../../outputs/chimera16/dueldesk_local/pecan.html). Follow the diamond through the last four sightline samples. The other ring marks a possible opponent. Every call needs a full second without a personal shot, opposing gun damage either way or death. The event must then happen in the next four seconds.

[First calls](development/pecandeck.csv) cover 1,811 eligible development rounds. Lists overlap. Both lead columns are medians among hits. Activity means the earliest personal shot, gun damage or death.

| Call | Hits / calls | Misses | Forecast / observed | To activity | To event |
| --- | ---: | ---: | ---: | ---: | ---: |
| Death ≥25% | 320 / 987 | 667 | 29.7% / 32.4% | 2.12 s | 2.79 s |
| Direct death ≥25% | 296 / 898 | 602 | 29.9% / 33.0% | 2.13 s | 2.72 s |
| Death after possible steps without an incoming line ≥20% | 286 / 1,000 | 714 | 25.7% / 28.6% | 2.01 s | 2.87 s |
| Gun damage ≥40% | 667 / 1,310 | 643 | 46.6% / 50.9% | 2.22 s | 2.39 s |
| Takes damage first ≥25% | 267 / 882 | 615 | 29.2% / 30.3% | 2.31 s | 2.52 s |
| Deals first and survives ≥20% | 168 / 673 | 505 | 23.0% / 25.0% | 2.37 s | 2.59 s |

- Natus Vincere–Spirit, Dust2 round 14 at 90 s. T5 takes damage at +4.09 s and falls at +4.44 s. The possible step cue does not establish hearing.
- FURIA–Vitality, Overpass round 14 at 70 s. T2 dies at +3.61 s but fires at +0.98 s. The 51.9% call misses the warning requirement.
- Spirit–Vitality, Mirage round 23 at 95 s. CT5 deals first at +1.14 s and gets two kills, then dies at +3.88 s. T win despite the exchange.

For 172 of the 320 correct death calls, even the first personal activity was at least two seconds away. The selected player's side won just 29 of those 320 rounds. Those calls can select already disadvantaged players. For private review, pause before the first shot and ask which teammate could cover the move from the information available then. Keep opposing positions and spectator predictions out of player advice.

## Quince · Who answers back?

[Open the offline spectator replay](../../outputs/chimera16/dueldesk_local/quince.html). The diamond marks the player whose first second must stay quiet. Watch both players' paths and check which one hits first. Reply requires return damage from that opponent pair within a second of the first hit, all by five seconds.

[First calls](development/quincedeck.csv) across 1,811 eligible rounds overlap between lists. Lead measures time to first damage on correct calls.

| List | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Sequence ≥25% | 145 / 555 | 410 | 30.2% / 26.1% | 2.14 s |
| Direct ≥25% | 125 / 444 | 319 | 30.4% / 28.2% | 2.39 s |
| Paths ≥25% | 154 / 589 | 435 | 29.8% / 26.1% | 2.29 s |
| Possible steps without recent incoming line ≥20% | 134 / 614 | 480 | 24.7% / 21.8% | 2.15 s |
| Pair, either direction ≥40% | 310 / 688 | 378 | 47.0% / 45.1% | 2.05 s |
| Reply ≥6% | 35 / 369 | 334 | 7.0% / 9.5% | 2.11 s |

- Falcons–Vitality, Inferno round 10 at 70 s. CT1 hits T4 at +2.14 s and kills T4 at +2.34 s without return damage.
- Falcons–The MongolZ, Mirage round 23 at 70 s. T1 hits CT3 at +1.67 s. CT3 hits back at +1.83 s but dies at +1.97 s. T win.
- MOUZ–Vitality, Dust2 round 2 at 70 s. A 51% CT4 first-hit call misses. CT4 never fires in the window.

[At the first common pause](development/quincepolicy.csv), Sequence named both participants and direction correctly 153 times vs 145 for Direct in 595 rounds. Paths got 176 vs 180 for Sequence in 688. In a separate retrospective review of the Paths selections, players who dealt first against any opponent and survived five seconds won 76/117 rounds, compared with 55.3% expected at the pause. Those who took first damage and died won 23/104 vs 36.5% expected. These outcomes select different situations and cannot establish the effect of a particular move.

For private review, replay only the player's own cues. Ask which teammate could cover their retreat if they take damage first. Keep named enemy forecasts out of player advice.

## Redbud · Who survives the exchange?

[Open the spectator replay](../../outputs/chimera16/dueldesk_local/redbud.html). Follow the marked player through a quiet first second. On the trade lists either member of the pair can get the kill. On the survival lists both the opening damage direction and the surviving player must match. Lead is to the first damage on correct calls.

| First call in each of 1,811 eligible rounds | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Sequence trade ≥4% | 15 / 351 | 336 | 4.8% / 4.3% | 1.58 s |
| Parallel trade ≥4% | 14 / 380 | 366 | 4.9% / 3.7% | 1.51 s |
| Hits and survives ≥20% | 91 / 364 | 273 | 23.9% / 25.0% | 2.06 s |
| Takes damage and falls ≥20% | 53 / 255 | 202 | 24.0% / 20.8% | 2.38 s |
| Step cue then hits and survives ≥15% | 66 / 353 | 287 | 19.0% / 18.7% | 2.06 s |
| Either damage direction ≥40% | 333 / 739 | 406 | 48.1% / 45.1% | 1.97 s |

**Wait for damage before discussing a possible trade.** The [pre-contact lists](development/redbuddeck.csv) miss too often for confident narration. In a separate hidden-attacker test activated at first damage, 37 of 121 calls at 20% preceded an ally killing the attacker. Only 25 were ordered trades. Lead from activation was .875 s, with 13 giving at least another second.

- PARIVISION–Vitality, Mirage round 21 at 25 s. T3 hits CT2 at +2.33 s. CT2 kills T3 at +2.66 s. T2 trades CT2 just .14 s later. The useful replay question is where T2 was before the first hit.
- Legacy–M80, Dust2 round 5 at 10 s. CT1 kills T1 at +2.38 s. No one trades CT1. Two more Ts die to CT2.

For player review, use only teammate locations and the player's own cues. Ask whether a teammate could cover the next move and how quickly they could respond. The distance comparison does not prescribe a spacing rule.

## Salal · The first angle after impact

Use the local spectator replay at `outputs/chimera16/dueldesk_local/salal.html`. Pause 250 ms after damage. Scrub from before the injury to the pause, then reveal the response. The [six lists](development/salaldeck.csv) overlap. Each takes one first call per round. A named hit must be the first teammate gun damage on the shooter and arrive 17 to 112 ticks after the pause. Earlier hits count as misses.

| Call | Hits / calls | Misses | Forecast / observed | Median lead | At least 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named helper ≥30% | 201 / 579 | 378 | 38.3% / 34.7% | .55 s | 40 |
| Projected paths ≥30% | 258 / 679 | 421 | 42.0% / 38.0% | .61 s | 38 |
| Any ordered trade ≥35% | 159 / 342 | 183 | 46.3% / 46.5% | .52 s | 37 |

The projected list covered 679 of 1,798 rounds. In 107 calls the response came too early. The extra hits mostly suit slow replay. Use the following clips to distinguish landing damage from completing a trade.

- MOUZ–Vitality, Dust2 round 7, 87.05 s after freeze. With T2 down, the projection put T5 at 84% to hit CT1 in the window. T5 killed CT1 after .27 s. T won.
- NAVI–Spirit, Dust2 round 24, 47.92 s. T5 hit CT2 after .19 s, too soon for the call, and died after .45 s. CT won.
- NAVI–PARIVISION, Mirage round 12, 68.80 s. T3 picked up a possible new line, hit CT4 after .75 s and completed the trade after .84 s. CT still won.

For player review, hide opposing positions. Use the player's last visible angle and teammate reports. Ask whether the shoulder was still exposed after the crosshair cleared the corner and which teammate was ready to follow. A nearby gun or step event cannot tell us whether anyone heard it.

## Tupelo · Does the angle change the read?

Open the local spectator replay at `outputs/chimera16/dueldesk_local/tupelo.html`. Review the injury, then pause a quarter second later. The Roster and Context numbers are estimates at the same time. A difference between them is a prompt to examine the fight. The diagram includes unseen opponents. For each player still alive, compare the chance of firing before taking gun damage over half a second with the chance of falling over 1.75 seconds.

| First call per round | Hits / calls | Misses | Forecast / observed | Median lead | At least 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Helper ≥30% | 266 / 670 | 404 | 42.4% / 39.7% | .63 s | 51 |
| Edge ≥15% | 115 / 384 | 269 | 30.0% / 29.9% | .64 s | 22 |
| Long ≥10% | 51 / 487 | 436 | 12.6% / 10.5% | 1.31 s | 51 |
| Any trade ≥35% | 175 / 351 | 176 | 45.5% / 49.9% | .56 s | 43 |

The [lists](development/tupelodeck.csv) overlap. Helper calls cover 670 of 1,798 rounds. Long requires the first helper hit at least one second after the pause. In 119 of its calls someone helped too early. Keep the long calls for replay review.

- MOUZ–Vitality, Nuke round 9, 104.16 s after freeze. CT1 is down to 18 HP. CT4's projected open points go from zero to three to nine. CT4 hits T2 after .78 s and trades at .98 s. Context gave CT 37% to win versus 52% from Roster. T won despite the trade.
- Aurora–MOUZ, Mirage round 7, 52.94 s. T5 also projects into an opening. T5 only fires after 1.53 s and never lands the predicted helper hit. T wins anyway.
- MOUZ–Vitality, Dust2 round 8, 35.19 s. The projection never opens within .75 s. T2 takes damage at .95 s, then trades CT2 at 1.02 s. The short projection has a real horizon.

For player review, use the last angle actually reported and friendly movement. Ask when the second player could cover the teammate and whether that player's own view was obstructed. Do not infer an enemy location from the spectator diagram or assume a sound was heard.

## Ulmus · A likely kill and the rest of the fight

Use `outputs/chimera16/dueldesk_local/ulmus.html` for offline spectator review. Pause 250 ms after the injury. Check both rings, then look for another fight that could change the numbers. The expected balance covers the next 1.75 seconds from the wounded side's perspective. Win odds use Tupelo Context.

| First call per round | Hits / calls | Misses | Forecast / observed | Median lead | At least 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named kill ≥45% | 1,001 / 1,447 | 446 | 65.1% / 69.2% | .16 s | 31 |
| Teammate kills shooter ≥25% | 381 / 814 | 433 | 42.7% / 46.8% | .39 s | 65 |
| Different pair ≥20% | 340 / 743 | 403 | 36.3% / 45.8% | .52 s | 65 |
| Delayed gun hit ≥25% | 209 / 621 | 412 | 31.8% / 33.7% | .83 s | 73 |

The [six lists](development/ulmusdeck.csv) overlap. The kill list covered 1,447 of 1,798 rounds. Its short lead makes it useful for slow replay. Cover can succeed while the injured player survives. Late requires first damage in the called direction more than half a second from the pause.

- Spirit–The MongolZ, Dust2 round 3 at 20.89 s. T2 has a clear opening on CT4, but it narrows under continued movement. T2 trades CT4 after .42 s. T4 then kills CT1. T wins.
- Monte–paiN, Dust2 round 18 at 34.30 s. All nine points stay open in the projection. CT4 has an 82% forecast to kill T1 but falls to T1 after .20 s. An opening can work both ways.
- The MongolZ–Vitality, Dust2 round 16 at 70 s. T3 hits CT3 after .98 s and finishes the kill. Three other Ts already fell in the first .69 s. The model expected a balance of −1.35 for T despite 81% round odds. CT wins.

For player review, hide all opposing tracks. Update the last friendly report using the public kill feed before discussing a response. Ask who could follow the first contact and whether another teammate needed support elsewhere. Nearby sound events alone cannot answer that question.

## Viburnum — watch the second threat

Run viburnumdeck16 and open outputs/chimera16/dueldesk_local/viburnum.html. Spectator only. The six [lists](development/viburnumdeck.csv) overlap and start .25 seconds after damage. They take one qualifying pause per round. All times below start at the pause.

| Call | Hits / calls | Misses | Expected / observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: |
| Both fall ≥25% | 101 / 266 | 165 | 31.8% / 38.0% | .58 s |
| Named kill after ≥1 s at 12% | 77 / 585 | 508 | 15.7% / 13.2% | 1.30 s |
| Trade ≥15% | 58 / 236 | 178 | 19.7% / 24.6% | .71 s |
| Trade completed after ≥1 s at 7% | 20 / 235 | 215 | 9.2% / 8.5% | 1.38 s |

Trade calls cover 236 of 1,798 rounds. Only 15 hits gave a second of warning. Use the late lists to find examples for review. The false alarms are too frequent for confident narration.

- G2–MOUZ, Inferno round 22, 20.42 s after freeze. T2 kills CT4 after .05 s. CT1 kills T3 at .62 s and T2 at 1.53 s. A late trade lands after an intervening duel. CT wins.
- MOUZ–Spirit, Mirage round 24, 41.12 s. T4 finishes CT1 after .05 s. The model gives a 40% chance of a trade. Instead T4 kills CT2 at .55 s. T wins despite the 84% forecast for CT.

In the [quiet teammate study](development/viburnumview.csv) separate individual forecasts improved delayed engagement Brier from .212567 to .211195 across 8,496 injuries. A calibrated 60% call was right 170 times in 267 rounds, with 97 misses and median 1.54 s lead. Only 52 hits preceded the wounded player's death. Engagement could involve a different fight. Older footstep proxies worked similarly. Actual perception is unknown.

For player review hide enemy tracks and forecasts. Pause on a friendly damage report. Ask which teammate could follow, what information they had and whether they were already covering another lane. Check the public feed before crediting a rescue.

## Willowfin — follow someone outside the opening duel

Run willowfindeck16 and open outputs/chimera16/dueldesk_local/willowfin.html. Pause at the original hit. These [six overlapping lists](development/willowfindeck.csv) use both teams' information for offline spectator review. Each keeps one qualifying call per round.

| Call | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Player in a lethal exchange ≥45% | 209 / 399 | 190 | 49.9% / 52.4% | 1.55 s |
| Exact killer and victim ≥20% | 125 / 527 | 402 | 23.7% / 23.7% | 1.56 s |
| Third party hits helper ≥12% | 107 / 564 | 457 | 15.4% / 19.0% | 1.80 s |
| Player kills then gets traded ≥10% | 55 / 477 | 422 | 13.0% / 11.5% | 1.47 s |

Entry covers 399 of 1,798 rounds. The first three lists require the watched player's first relevant exchange to start one to three seconds later. The trade list measures lead to the return kill. Use entry to choose a camera. Avoid promising a particular kill.

- MOUZ–Spirit, Nuke round 8, 41.89 s after freeze. CT2 kills T4 and then T1. Watch CT3, who has no straight opening on T3 in the projection. CT3 kills T3 at +2.86 s. The entry estimate was 63%, up from 48% without routes.
- Aurora–PARIVISION, Dust2 round 2, 45.12 s. After T4 hits CT3, CT1 gets a 65% entry forecast. Nobody dies in the next three seconds. T wins.

A separate [outside threat test](development/willowfincue.csv) selects a potential trader and predicts who first hits them. Delayed attacker Brier improved .162443 to .160971. Across the full three seconds 341 of 786 first alerts at 25% were correct, but just 122 gave a second of warning.

For [friendly review](development/willowfinview.csv), hide unseen opponents and ask which teammate could reply before the injured player fell. Among 8,496 injuries, quiet helpers hit the shooter 1,423 times, only 420 before victim death. Only 137 had a full quiet second first. Predicting the two steps separately failed to improve the direct score. The teammate who trades a death and the one who can reach the fight in time to help face different situations. A demo cue cannot tell us what they heard.

## Xylia — replay a new sight line

Run xyliadeck16 and open outputs/chimera16/dueldesk_local/xylia.html. Choose a player outside the original duel. Reveal unlocks a second scrubber with two seconds of recorded movement at quarter-second intervals. Crosses mark last available live samples. Both teams are visible to spectators. A sight line may be one-sided, and short peeks can fall between samples.

| First call per round | Hits / calls | Misses | Forecast / observed | Median lead | Hits ≥1 s ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lethal exchange ≥45% | 275 / 555 | 280 | 50.7% / 49.5% | 1.67 s | 275 |
| New line ≥55% | 651 / 999 | 348 | 65.4% / 65.2% | .50 s | 207 |
| Named late line ≥25% | 92 / 310 | 218 | 28.2% / 29.7% | 1.25 s | 92 |
| Fires first ≥40% | 439 / 875 | 436 | 49.1% / 50.2% | .70 s | 142 |
| Kill and survive ≥20% | 262 / 956 | 694 | 25.3% / 27.4% | 1.18 s | 159 |

The [lists](development/xyliadeck.csv) overlap. New line covers 999 of 1,798 rounds. The lethal exchange list finds more hits than Willowfin at the same threshold but also calls more rounds. At [matched clocks](development/xyliacall.csv), the two camera choices hit 304 versus 302 times in 625, an uncertain difference.

- FUT–Vitality, Mirage round 1 at 30.38 s after freeze. T4 and CT4 may see each other at +1.00 s. T4 fires at +1.02 and kills CT4 at +1.62. CT still wins. The sample is too coarse to measure reaction speed.
- Spirit–Vitality, Mirage round 7 at 66.12 s. CT4 receives an 88% new-line forecast. No new line registers within two seconds, yet CT4 kills T5 after .73 s. A forecast miss can flag a limitation of the visibility label.

For a player review use only friendly evidence. In the [step study](development/xyliaview.csv), team movement and individual reports helped predict who gives or takes the next hit. Inferred sound regions alone added little. With map routes and possible openings, the 12% list got 96 of 631 calls right, with 535 misses and 2.45 s median warning. Use it to ask who had support when a cue occurred. Leave enemy positions out of the player prompt. The demo cannot confirm awareness or communication.

## Yarrowbay · replay the exchange before explaining it

Open the local spectator page at `outputs/chimera16/dueldesk_local/yarrowbay.html`. Pause on any of four frames. Compare the two highlighted players, then reveal and scrub 33 samples at 62.5 ms spacing. A ring is a forecast. Only Named and Late line require that exact opponent. Plant and end unplanted cover 15 seconds. Win refers to the team that took the opening damage on this card.

[Replay calls](development/yarrowbaydeck.csv) cover 1,798 eligible rounds. New line at 55% got 831 of 1,190 calls right, 359 false, with .50 s median lead. Damage at 20% got 305 of 1,147, 842 false, 26.2% predicted versus 26.6% observed, .73 s median lead and 103 hits at least one second ahead. Secure got 289 of 1,056, 767 false, 1.13 s median lead. These are prompts for reviewing misses as well as hits.

- Falcons–FURIA, Mirage round 18 at 15.50 s. T4 and CT2 enter estimated mutual sight at +1.75 s. T4 fires at +1.86. CT2 hits first at +2.05 and kills T4 at +2.14. Firing first tells only part of this exchange.
- MOUZ–Spirit, Dust2 round 22 at 52.25 s. CT5 kills T3 at +2.02 and survives the window. T wins the round. Look at the other players and objective pressure before crediting the kill with round control.

For a player discussion use friendly evidence only. Ask which teammate was able to follow the turn and who still covered the original approach. In the [anonymous step study](development/yarrowbayview.csv), estimated routes improved one-second fire Brier .022261 to .022127 over 24,085 player observations. Among 2,659 fresh potential listeners, estimated bearing improved turn score .201333 to .198524 and direction matched 405 of 631 turns versus 368 with movement controls. At a 20% firing threshold only 25 of 88 calls matched, 63 false, with .33 s median lead. Demos cannot establish that anyone heard a cue, acted because of it or would have won by choosing differently.

## Zinnia · follow the third player

Open `outputs/chimera16/dueldesk_local/zinnia.html` for spectator review. A gold ring marks the third player on Return and Repeat. Reveal follows all three through the last two snapshots at +2.5 and +3 seconds. If C4 is unheld, the plant forecast uses pressure around the last recorded release. Pickup covers the next five seconds. The release point can differ from the resting spot.

[Exact three-player calls](development/zinniadeck.csv) are rare. Across 1,798 eligible rounds the 8% Return list matched 63 of 467 calls, 404 misses, 13.5% predicted and observed. Median lead to the second kill was .75 s, with 25 hits at least a second early. Repeat at 5% matched 48 of 505, 457 misses, 8.1% predicted and 9.5% observed, with 1.58 s median lead. On a separate [update after a kill](development/zinniacue.csv), the 20% list correctly named 101 of 250 returns, 149 misses, 33.9% predicted and 40.4% observed. Median lead was .52 s. These prompts work best with a paused replay.

- Falcons–The MongolZ, Mirage round 8 at 72.22 s after freeze. CT2 kills T1 after .14 s and T5 trades CT2 after .30 s. CT still wins. Pause before the first death and trace who already has a line.
- Spirit–The MongolZ, Dust2 round 6 at 47.98 s. The model expects CT2 to kill T2 and then T3 with 30.6% probability. CT2 kills T2 at +.11 s, then T3 trades CT2 at +.64. The players were right and the second kill went the opposite way.

For player review ask who could follow a teammate's movement while maintaining coverage. Use only the friendly view. The [step update](development/zinniaview.csv) revisited 4,055 quiet team snapshots one second later with friendly health intact and all ten alive. Movement relative to plausible step locations improved first-dealer Brier from .106444 to .106305. Fresh individual step reports added .000421 beyond team totals and personal gunfire. Older or reassigned reports lost that gain. For either dealing or taking the first damage, the 20% list named 41 of 155 players correctly with 1.31 s median lead and 114 misses. There was no reliable directional advantage or round-win gain. Demo events cannot establish what anyone heard.

## Aster · who takes the bomb and who covers?

In the local spectator replay at `outputs/chimera16/dueldesk_local/aster.html`, the green square at impact marks the carrier or a projected release point. A defender ring is a camera suggestion. Use the [three new lists](development/asterdeck.csv) to compare a pickup with a successful outcome for the team. Movement ends at three seconds and the text includes later pickups.

- Recover at 45% named 144 of 249 correctly across 911 eligible rounds. There were 105 misses, 58.2% predicted versus 57.8% observed and 1.74 s median lead. Late safe got 109 of 284 with 2.44 s median lead. Handoff got 71 of 382 across 1,762 rounds, 311 misses and 1.95 s median lead.
- FURIA–Spirit, Mirage round 21 at 76.59 s. The model gives T5 an 84.7% chance of collecting. T2 collects after 2.84 s and T5 kills CT2 just .02 s later. Watch how the recovery and covering roles differ. The demo cannot establish whether either player planned it.
- MOUZ–Spirit, Mirage round 15 at 78.92 s. T1 drops the bomb at +.17 s. T2 kills CT1 at +2.27 and collects at +4.06. CT wins anyway.

The [post-kill update](development/astercue.csv) at a 50% threshold got 57 of 83 calls right with a mean forecast of 60%. Twelve misses reversed the outcome, five chose the wrong player and nine saw no exchange. Median lead was .23 s and only five correct calls came at least a second early. Use this for paused commentary.

For players, use the [friendly-only study](development/asterview.csv) and ask who was able to cover while someone else moved toward the drop. On 881 carrier deaths the three-second improvement was uncertain. At 40%, 39 of 78 named helpers damaged the killer before pickup. The movement control got 41 on those same clocks. Leave unseen positions out of advice. Reconstructed cues cannot establish hearing, intent or causation.

## Bayberry · Separate the recovery from the fight

Pause one second after damage in `outputs/chimera16/dueldesk_local/bayberry.html`. This spectator review shows both teams. The green square estimates the release point. Compare the current forecast with the one using older positions, then reveal the next two seconds of movement. Later events appear in text. [Six lists](development/bayberrydeck.csv) keep the first qualifying call per round among 968 eligible rounds.

- Collect at 60% got 134 of 189 right, 55 false alarms. Mean forecast 73.4%, observed 70.9%. Median lead 1.06 s with 72 correct at least one second early. Directed at 55% got 137 of 242, 66.1% expected versus 56.6% observed. Median lead was only .16 s.
- Trio at 15% got 33 of 159, just five with one second of lead to both events. On Ancient, NAVI–Spirit round 40 at 14.34 s, CT1 hit T1 after .08 s and T4 recovered at .45 s. CT won. On Dust2, The MongolZ–Vitality round 6 at 14.02 s, T5 collected after 1.97 s but the predicted T3–CT4 exchange never registered as a unique first hit in the window. The model had given the combination 75.5%.
- After a kill, a 20% threshold for the next participant gave 54 correct calls a second early in 216 rounds. Another 77 named the participant correctly too late. Use this for replay discussion.

[With friendly telemetry](development/bayberryview.csv), ask which teammate can reach the release and who is free to keep watching another angle. Across 3,019 pauses, 238 had a safe pickup and another T dealing damage within two seconds either side of it, after the pause. Averaging over possible collectors improved helper Brier .074281 to .072981 [.000177, .002539 gain]. Safe pickup at 70% got 54 of 72, with 36 a second early. Naming both at 10% got 29 of 212. When a T took the initiating damage, only 13 of 120 pair calls hit. In 122 of 238 observed cases the other T was over 1,000 units away at the pause. Avoid inferring cover, hearing, unseen enemy positions or a winning decision from concurrency.

## Camellia · Which player enters next?

At impact, choose a player outside the current duel. In the spectator replay at `outputs/chimera16/dueldesk_local/camellia.html`, reveal the next three seconds and the updated round estimate at one second. [Eight lists](development/camelliadeck.csv) each take the first qualifying call per round from 1,798 rounds.

- Entry at 50% got 166 of 307 right, 141 false alarms, 53.7% predicted and 54.1% observed. Median lead was 1.73 s. Naming the opponent at 40% got 68 of 143 right. Calling the first hitter at 22% got 53 of 221 right. The lists overlap.
- Falcons–MOUZ on Dust2, round 6 at 41.33 s. CT1 hit T4 at +1.02 s, T4 killed CT1 at +1.16 s and CT2 traded at +2.47 s. This was one of only five correct trade calls in 117. Use the replay to study spacing. Trade predictions remain unreliable.
- G2–Vitality on Anubis, round 4 at 42.50 s. CT1 killed T2 and survived the window, but T won. On Ancient, Astralis–The MongolZ round 19 at 63.09 s, CT4 hit T1 too early at +.92 s, died almost immediately and still won with the team.

[Using friendly information](development/camelliaview.csv), ask who still has a safe route to support a teammate. Require a second without firing, gun damage or death, then dealing damage and surviving through three seconds or round end. Staged and direct predictions tied, .154699 versus .154647. At 15%, 82 of 553 first calls hit versus 62 for the closest teammate and 83 for direct prediction. Among 307 comparisons at similar distances from the injured player, those with a new estimated footstep cue survived less often, 88.3% versus 94.8%. The difference in delayed successful hits remained uncertain. Danger nearby may explain the cue. Avoid claiming anyone heard it or directing a player toward an unseen enemy.

## Dahlia · Where to look after a kill

The local spectator replay at `outputs/chimera16/dueldesk_local/dahlia.html` starts on a gun kill. Compare the next fight anywhere with the original killer's next exchange. Reveal unlocks the recorded two seconds and a quarter-second forecast update when eligible. [Seven lists](development/dahliadeck.csv) each keep the first crossing per round among 1,809 eligible rounds.

- At 70%, Next identified both players and direction on 177 of 231 calls. Mean forecast 79.2%, observed 76.6%, 54 misses. Median warning was .28 s. Trade at 60% got 163 of 218 right, but only 17 at least a second early. Late reply got 41 of 238 right. Use these as review prompts.
- MOUZ–Spirit on Nuke, round 16 at 63.75 s. T3 kills CT4. T4 kills CT3 just .06 s later elsewhere, then CT5 trades T3 at .44 s. CT wins despite the initial 76% T forecast.
- FURIA–Vitality on Overpass, round 7 at 107.56 s. The forecast gave T3 a 90.7% chance to trade CT5, falling to 53.7% for the next kill after .25 s. No qualifying gun exchange followed.

[Player review](development/dahliaview.csv) can ask which directions needed checking after the shot. When no surviving opponent was in estimated view and gunfire came from multiple estimated directions, the killer took damage first on 70 of 194 first alerts. Only ten gave a second of warning. Directional forecasts improved .128809 to .128223 across all kills but lost that advantage at the first qualifying kill per round.

Among players with little prior turning, stable HP and no surviving enemy in estimated team sight, 232 turned toward a lateral step cue versus 39 away within half a second across 423 cases. For gunfire it was 78 versus 13 across 140 cases. The difference from comparable nearby silent threats was uncertain. A demo cannot tell us what someone heard or why they turned. Keep hidden threat locations out of player advice.

## Elderberry · Who changes direction?

At a gun kill, pause the local spectator review in `outputs/chimera16/dueldesk_local/elderberry.html`. Pick a player outside the kill, then reveal their half-second turn and displacement. A turn requires 15 degrees. The dominant movement component must reach 35 units. [First calls](development/elderberrydeck.csv) span 1,809 eligible rounds.

- Strafe at 75% correctly named player and direction on 150 of 189 calls, 39 misses, 77.9% expected versus 79.4% observed. Turn at 40% got 102 of 179 and Turn and secure got 38 of 268. Secure alone got 61 of 233, median 1.03 s to the kill.
- Legacy–M80 on Dust2, round 4 at 81.41 s. After CT5 killed T5, T4 turned right and advanced. At +.50 s the reconstruction showed no opponent in sight. T4 got a kill at +1.81 s and T won. In Aurora–PARIVISION on Dust2, round 1 at 87.73 s, T3 turned right but never got the forecast kill.
- In two Inferno rounds, a lone CT without a kit retrieved one after eliminating the last T and defused. Check the clock, available kits and pickup time before calling a round over.

In [friendly review](development/elderberryview.csv), estimated cue direction helped predict turns slightly. The evidence for surviving trades remained weak. [Nearby teammates](development/elderberrycue.csv) sometimes advanced together, but only 95 of 2,387 observed advances had a subsequent exchange with the killer after crossing the movement threshold. Describe the movement. Avoid assuming a coordinated chase, hearing or unseen enemy locations.

## Foxglove · Slowdown or imminent fight?

Open the local spectator review at `outputs/chimera16/dueldesk_local/foxglove.html`. Look for a player entering at 120 units per second or faster outside the kill. Reveal the next half second, then watch who deals damage and who survives. The [six lists](development/foxglovedeck.csv) use the original Chain forecasts and one call per eligible round per list. Rounds can repeat across lists.

- Carry at 95% was correct 376 times in 388 calls from 1,808 eligible rounds. Slow at 43% had 148 hits and 141 misses. Redirect at 28% got 100 of 343. The predictable part was often continuing in the same direction.
- Slow and hit produced 72 hits in 310 calls, 20.9% expected versus 23.2% observed. Median lead to damage was 0.68 s. Slow and secure got 33 of 287. A low displacement rate also occurs during a reversal or injury.
- In NAVI–Spirit on Ancient, round 16 at 32.47 s after freeze, T4 killed CT5. T3 slowed from 189 to 58 units per second, dealt damage at +0.62 s and scored a kill at +0.92 s. T won. In Spirit–Vitality on Mirage, round 13 at 39.69 s, CT1 changed direction and dealt damage at +0.80 s but never secured the predicted kill. CT still won.

[Death warnings](development/foxglovealert.csv) start half a second after the original kill. At 50%, the first warning in 572 of 1,809 rounds named a player who fell within the next 1.5 s on 371 occasions. There were 201 false alarms, 65.3% predicted versus 64.9% observed. Median lead was 0.27 s and only 35 hits gave a full second. Use these as replay markers. When focusing only on the original killer, 205 of 341 warnings were correct and 184 were trades by the first opposing lethal exchange definition.

For friendly review, ask which teammate was already engaged and whether there was a safe way to help. In 736 spectator cases with a recently firing teammate in estimated view, 179 quiet partners fired in the next second, 24.3% versus 20.6% expected. Only 77 damaged the same opponent within half a second of firing. A possible sound cue alone supports checking for contact. Avoid naming hidden enemies or prescribing a stop from this evidence.

## Gentian · First hit and return fire

Open `outputs/chimera16/dueldesk_local/gentian.html` for spectator review. Follow a player outside the original kill, call their first damage exchange and reveal the next two seconds. [First calls](development/gentiandeck.csv) use the Direct model across 1,809 eligible rounds. Each list can pick a different moment in the same round.

- Dealt named the opponent and called the first hit correctly 217 of 257 times, 40 false alarms, 84.1% expected and 84.4% observed. Median lead was only 0.125 s. Timed also required the correct half-second bin and got 229 of 310. Late reached 1.42 s median lead but only 144 of 490 were correct.
- Secure got 211 of 335 and Return got 15 of 124. In NAVI–Vitality on Inferno, round 12 at 68.09 s after freeze, CT3 killed T1 at +0.391 s but died at +1.594 s. T won. In Falcons–MOUZ on Mirage, round 16 at 73.86 s, CT3 killed T2 at +0.141 s and fell at +0.812 s. CT still won. Check the other fights before crediting a single response with deciding the round.
- In PARIVISION–Aurora on Dust2, round 1, CT2 killed T2. T3 fired. T4 had an estimated line to T3 around the shot. T1 did not. Neither teammate had a sampled line to CT2 since the kill. CT2 then killed T3 and T4 killed CT2. This sequence is consistent with a trade. The demo cannot establish a call, awareness or intent.

For a friendly review, use a possible sound to prompt a check of teammate readiness and available cover. Keep unseen opponents off the player display. The 40% contact alert reached 987 of 1,803 eligible rounds. It gave 602 hits, 385 misses, 60.0% predicted versus 61.0% observed. Median lead was 0.64 s, with 186 hits at least a second ahead. The direction was right on 354 of those 602 exchanges.

## Heather · One casualty or a trade?

Open the local spectator review at `outputs/chimera16/dueldesk_local/heather.html`. Pause at a kill and name the next casualty before revealing the following two seconds. Each [list](development/heatherdeck.csv) takes at most one call from each of 1,809 eligible rounds.

- Next named the first casualty and opposing shooter correctly in 299 of 428 calls. It had 129 false alarms, 68.1% predicted versus 69.9% observed and 0.33 s median lead. Late got 101 of 752 with 1.36 s median lead. Exactly two casualties named in advance was overconfident, 15 of 160 correct versus 19.4% expected.
- In Falcons–The MongolZ on Mirage, round 8 at 72.36 s after freeze, CT2 killed T1. T5 killed CT2 just 0.156 s later. CT still won. In FURIA–Vitality on Overpass, round 7 at 107.56 s, the model expected T3 to kill CT5 with 86.6% probability. Nobody else fell during the window.
- The friendly pair contact alert at 40% had 651 hits and 403 misses at the half-second update. It predicted 61.6%, observed 61.8%, and gave a full second of lead on 112 hits. Use a possible report to review whether friendly players could cover one another. Avoid inferring who heard it or where a hidden opponent was.
- The 50% T-elimination alert was correct 169 of 263 times, median lead 1.48 s. Check time left and whether the team can still plant before announcing that the round is over.

Fixed missing kill-time win estimates on 135 older spectator cards in Elderberry, Foxglove and Gentian when the round ended before the next update. Their aggregate scores were unchanged.

## Iris · Who covers the fight?

In the offline spectator deck at `outputs/chimera16/dueldesk_local/iris.html`, freeze the likely pair and look for another player with a line to either opponent. Reveal the next two seconds and check who took the first shot that dealt damage. [Four lists](development/irisdeck.csv) include the misses.

- Split called the casualty and survivor correctly 122 times in 156 rounds out of 1,809 eligible. It predicted 75.1% and observed 78.2%, with 34 false alarms and only 11 hits a second ahead. Third included an extra estimated line. It hit 70 of 101 calls in 247 eligible rounds. Only 42 of 115 possible helpers first exchanged damage by hitting that target.
- In Falcons–FURIA on Mirage, round 14 at 64.86 seconds after freeze, CT4 killed T1 a tick later. T4 damaged CT4 at +0.234 seconds and died at +0.375. CT4 survived and CT won. In NAVI–Spirit on Dust2, round 14 at 87.28 seconds, the model gave T4 falling and CT5 surviving 77%. T5 hit CT5 at +0.172 and T3 killed CT5 at +0.547. CT still won.
- Median lead from simultaneous sight to trade was 0.39 seconds. Only 14 of 134 trades had a second of warning. For friendly review ask whether a teammate could cover a firing player and still get out. The 50% join alert got 83 of 130 with 47 false alarms, predicting 69.5% against 63.8% observed. Only 17 calls named the right teammate a second ahead. Leave opponent locations and spectator estimates out of player advice. Demo events cannot establish hearing, sight or intent.

## Jasmine · Can two players get out after the trade?

Open the spectator review at `outputs/chimera16/dueldesk_local/jasmine.html`. The gold player is the second potential trader. Before reveal, check who is already shooting, whether either has a line to the killer and how much time remains. The [five lists](development/jasminedeck.csv) take one first call per round each. They start before two enemies have simultaneous estimated sight to the killer. A later shared view is optional here.

- Safe called the correct trader and both teammates surviving 187 times in 314 calls across 1,809 eligible rounds. It predicted 56.3%, observed 59.6% and missed 127 times. Median lead was 0.41 seconds. Only 25 successes had at least a second of warning. Requiring the trade after one second gave 45 of 323 correct. Use Late for review.
- In NAVI–Spirit on Dust2, round 1 at 76.67 seconds after freeze, CT2 fired at +0.156 and traded T5 at +1.141 seconds. CT2 and CT4 lived. CT4 never fired during the window. The forecast got both survivors right but this sequence gives no evidence that CT4's fire helped.
- In The MongolZ–Vitality on Mirage, round 14 at 68.36 seconds, CT4 fired at +0.969 and CT5 traded T1 at +1.141. Both lived through the window and T won the round. Check remaining numbers and the objective before crediting a trade with reversing the round.
- After a plant, compare travel time and the remaining defuse time. On the first three-point change in T odds between Cross and Finish per round, Finish picked the winner in 135 of 197 compared with 126 for Cross. The larger eight-point shifts covered just 36 rounds. These comparisons were selected during development.
- For the friendly review, pause at a teammate's first burst. Check whether you can cover their line, and whether either player has a way out. Only three of 143 alignment calls gave a full second of warning before a successful join. Never put enemy positions from the spectator review into a player prompt.

## Kalmia · Watch the first hold

Open `outputs/chimera16/dueldesk_local/kalmia.html` for offline spectator review. The square marks the planter's recorded position. Freeze at a kill and choose who will touch the bomb. After reveal, scrub through round end. The attempt label uses full ticks so a short tap can disappear between the 41 displayed frames.

- [Start](development/kalmiadeck.csv) called 193 of 617 eligible rounds and correctly named 103 next defusers. It predicted 53.7% and observed 53.4%. Of the 90 false calls, 55 had no attempt and 35 named the wrong CT. Median lead was 5.25 seconds. Hold got 54 of 134 right and Retry only 6 of 105.
- In MOUZ–Spirit on Mirage, round 17, CT5 started 12.875 seconds after the pause and completed the five-second hold. In round 43 CT3 started 2.75 seconds after the pause and released after about two seconds. CT3 still finished on a later attempt. The first-hold forecast missed.
- In NAVI–PARIVISION on Inferno, round 12, CT5 released 17 ticks after starting. The estimated line opened at tick 32 and T4 damaged CT5 at tick 43. A claim that the bullet forced the release would reverse the order.
- In friendly review, use the initial site call, kits and teammate routes to discuss who can start and who can cover. The CT-only alert named 59 of 141 correctly, 43.9% expected and 41.8% observed, with median lead 3.625 seconds. Avoid claims about an unseen opponent, what anyone heard or whether a teammate intended to cover.

## Lavender · Did the shot come before the release?

Open `outputs/chimera16/dueldesk_local/lavender.html` for offline spectator review. Freeze at the kill. Pick a CT and check the kit, route, time left and which players have already fired. Reveal to see the hold length, how many Ts were alive at the start and how many fired in the next second. A shot can come after the release. Full ticks determine outcomes even when a tap falls between displayed frames.

- [Start](development/lavenderdeck.csv) named the next CT correctly in 59 of 94 calls across 617 rounds, 60.2% expected and 62.8% observed. Median lead was 5.61 seconds. Of 35 misses, 27 had no attempt. Contested hit 27 of 60. Short under had 71 misses in 81 calls. Use these clips to study mistakes.
- G2–NAVI, Dust2 round 12. CT3 killed T5, started 1.906 seconds later with a kit and completed in five seconds. One T remained alive at the start and did not fire in the first second.
- FUT–Astralis, Mirage round 5. CT5 released eight ticks after starting. The estimated bomb line opened at +45 ticks. T1 damaged CT5 at +52. CT5 killed T1 at +73 but the Ts won. The first bullet came too late to explain the release.
- For a friendly review, pause a quarter second into an ongoing hold and check your kit, time budget, stance and available teammate cover. The first 60% completion calls hit 18 of 23 in 78 eligible rounds, 70% expected, median lead 4.75 seconds. Five failed. Keep enemy paths and spectator forecasts out of player advice. The observed stance and sounds establish neither intent nor what anyone heard.

## Magnolia · Watch the second shooter

Open `outputs/chimera16/dueldesk_local/magnolia.html` for spectator review. Freeze at the kill. Find the ringed opponent's previous burst, check the gold teammate's available angle and compare their next shots after reveal. The deck uses the original Bound forecasts. Its Backup list uses subtraction. The later Cover study tests a separate prediction of that role.

- [Safe](development/magnoliadeck.csv) called 192 of 1,809 rounds and was right 124 times, 71.8% expected and 64.6% observed. Median lead was .36 seconds. Just 12 successes gave at least one second. Late got 27 of 152 right and Backup 34 of 134. Review the misses as well.
- PARIVISION–Vitality on Mirage, round 17. After CT5 killed T5, T1 fired at +.125 seconds, T3 fired at +.141 and traded CT5 at +.500. CT2 killed T1 at +.875 and CT won. The forecast got the additional shooter right. These records do not establish who T1 aimed at.
- Spirit–Vitality on Nuke, round 21. T3 traded CT5 after .062 seconds. The model gave T5 a 64% chance of firing by another player's trade. T5 never fired in the window.
- Friendly review can use your last burst, the fallen teammate's position, cover, HP and teammate activity. In the separate durable trade test, the first 16% logistic calls got 17 of 110 right across 1,778 rounds. Only six had no personal gunfire or damage exchange during the first second. Keep these as replay prompts. Never relay a hidden opponent or assume a sound was heard.

## Nectar · A shot is only the first question

Open `outputs/chimera16/dueldesk_local/nectar.html` for offline spectator review. Freeze at the kill. Identify quiet teammates, predict who fires and name the first opponent each might damage. The movement replay spans two seconds. Read the event log for the third second. First target refers to the person the shooter first damages, even if they took damage themselves earlier.

- [Fire](development/nectardeck.csv) hit 212 of 217 first calls but only four gave a second of warning. Race got 397 of 1,191 with at least a second of lead. Late safe required the first target to be the killer, a personal trade and survival to the deadline. It hit 42 of 200, 18.9% expected, with 1.51 seconds of median warning. Only 27 of these hits also won the round.
- Falcons–MOUZ on Dust2, round 8. CT2 hit T4 at +.969 seconds. T4 fired at +1.000, damaged CT2 at +1.094 and killed CT2 at +1.594. T4 survived through the deadline. CT won the round.
- The MongolZ–Vitality on Mirage, round 2. CT4 was predicted to be the first quiet player to fire. CT2 fired at +.375 and hit T1. CT4 fired at +1.203 and also hit T1 before CT2 finished the kill. CT4 was late, but the first-shooter call missed.
- In a separate friendly review, use only your firing history, the teammate marker and friendly reports. The 50% firing calls hit 72 of 107 across 702 eligible rounds. Eighteen gave at least one second of warning and only 12 calls led to a durable trade. Use the clip to check whether you had cover and a teammate ready to follow. Avoid claims about hidden opponents or perceived sounds.

## Orchid · Follow the first exchange

Open `outputs/chimera16/dueldesk_local/orchid.html` for offline spectator review. Pause at the kill, find the ringed teammate and decide whether the killer or someone else will be involved in their first gun damage exchange. Check who hits first, who finishes and who survives. The roster shows both teams. The event log continues one second beyond the tracks.

- [Elsewhere](development/orchiddeck.csv) hit 168 of 186 first calls in 1,809 eligible rounds, 90.4% expected and 90.3% observed. Just 18 hits had one second of lead. Safe hit 112 of 190 with 78 false alarms. Late safe got 47 of 208 with 1.56 seconds of median warning. Only 29 of those 47 also won the round.
- Falcons–FURIA on Mirage, round 21. CT1 killed T3, then hit T5 at +.453 seconds. T5's first shot killed CT1 at +.766. T won. In the Recover list only 21 of 167 calls like this succeeded.
- FURIA–Vitality on Overpass, round 7. T3's predicted chance of facing CT5 exceeded 98%. T3 fired at +.312 but had no unique exchange by the deadline. Look for other players' actions before interpreting a burst.
- In the separate route study, NAVI–Spirit on Ancient, round 24, T3's projected path opened a second line. T3 traded CT2 at +1.094, hit CT4 at +1.797 and died to CT4 at +1.906. Among actual traders, 15 of 50 with projected crossfire died within the two-second window versus 41 of 653 without. This small retrospective comparison cannot show that another path would have saved them.
- Friendly review should stick to your last shot, cover and teammate positions. Check whether a teammate could follow your swing and where you could stop after firing. In 1,778 rounds the friendly 50% calls for shooting before taking damage hit 407 of 731, with 324 misses and only 79 hits giving a full second. Never turn spectator sightlines or simulated sound sources into hidden enemy callouts.

## Peony · Who can answer the trade?

Open `outputs/chimera16/dueldesk_local/peony.html` for offline spectator review. Freeze before the first trade, pick the trader and name the opponent who might hit them afterward. The extra gold ring marks the forecast source when available. On reveal, follow the trade for a fresh two seconds or until the round ends. Check the log when events extend beyond the tracks.

- [Name](development/peonydeck.csv) got 37 of 177 calls right across 1,809 rounds. There were 140 misses, including 88 without the predicted trade. Eleven hits gave a second of warning before the trade. Late safe got 53 of 171, 26.9% predicted and 31.0% observed, with 1.59 seconds of median lead. Just 31 of those 53 also won the round.
- G2–NAVI on Dust2, round 19. CT5 traded T1 at +.062 seconds. T2 hit CT5 at +.203 and killed CT5 at +.500. Compare FURIA–Vitality on Inferno, round 12. T1 traded CT3 at +.359. CT1 was predicted to answer but T1 took no counterfire within two seconds.
- MOUZ–FaZe on Overpass, round 14. CT5 traded T3. T1 killed CT5 after 91 ticks and CT4 killed T1 just one tick later. CT4 had already hit T1 at tick 46. Describe overlapping fire without implying a reaction in one tick.
- For a 5v4 review, mark every return to even numbers. In G2–Vitality on Anubis, round 14, CT2 killed T4. T3 traded CT2 at +.750 seconds and CT4 killed T2 at +1.219. The CT side led again. At 50%, the continuous lead-loss forecast got 291 of 448 calls right, with 157 misses and 135 correct calls at least one second ahead.
- Friendly review can ask where your next cover was and which teammate could follow when you fired. The 25% personal danger calls hit 382 of 887 across 1,809 rounds, with 505 misses and .48 seconds of median warning. Keep predicted enemies and spectator lines out of player advice.

## Quartz · Watch the fight after the equalizer

Open `outputs/chimera16/dueldesk_local/quartz.html` for offline spectator review. Freeze at the opening 5v4. Predict who falls first if the lead disappears, then identify a second pair who could change the numbers again. The rings show a forecast pair. Only Pair requires both names. Tracks cover two seconds and the log follows eight.

- [Pair](development/quartzdeck.csv) called 200 of 1,776 openings. It hit 105 with 95 misses, 55.7% predicted and 52.5% observed. Only 27 hits gave a full second. Late, which requires holding the lead for over two seconds first, hit 60 of 193 with 3.38 seconds of median lead. Back hit 54 of 214. The early window and the round can have different winners.
- Falcons–FURIA on Mirage, round 17. CT3 killed T5, T4 traded CT3 at +.312 and CT5 killed T4 at +1.781. CT kept the lead through the eight-second mark. T won the round.
- G2–NAVI on Ancient, round 17. The forecast gave CT a 47% chance of losing the lead and finishing the window ahead. T5 traded CT1 at +.141 and killed CT4 at +1.203. CT never regained the lead in the window.
- In the separate equalizer study, NAVI–G2 on Dust2, round 10, T4 killed CT5 to make it 2v2. The projected line opened for a different pair. CT3 hit T3 after 19 ticks and killed T3 after 38. In Spirit–MOUZ on Dust2, round 10, the half-second update flagged CT1, who killed T4 another 1.5 seconds later. Over 259 matched calls, moving projections got 146 names right versus 144 for static. Both had only 18 hits with more than a second of warning.
- Friendly review should ask which teammates had cover and where you could help after gaining a player. Calls naming a teammate other than the killer at 10% hit 80 of 456, including 26 with at least a second of lead. Do not turn a reconstructed sound, projected angle or hidden enemy position into player information.

## Ruby · Pause when the numbers become even

Open `outputs/chimera16/dueldesk_local/ruby.html` for offline spectator review. Freeze on the equalizer. Pick a pair, call which side goes ahead within two seconds, and check the count again at eight seconds. The two rings show the forecast pair. Gold marks a distinct equalizer. Only Pair requires both names. Tracks show two seconds and the log follows the longer window.

- [Pair](development/rubydeck.csv) called 179 of 1,088 eligible rounds at 46%. It got 109 right with 70 false alarms, 63.4% predicted and 60.9% observed. Current visible aim got 99 on the same calls. Median lead to the kill was .39 seconds. Ten hits gave at least one second and none gave a full second before the next shot. The list is useful for reviewing an exchange already in progress.
- The MongolZ–Vitality on Dust2, round 7. T2 killed CT5. CT4 fired 62 ms later and killed T2 at +.156. CT led at two seconds. T5 killed CT4 at +4.797 and T won the round. A correct immediate trade call can miss who gets the last reply.
- FURIA–Vitality on Overpass, round 7. The forecast gave T3 killing CT5 within two seconds 95%. T3 fired at +.312 but the kill came at +5.969. Score it as a miss. CT won.
- Regain hit 142 of 190, with 48 misses. Both, which requires the former leader to get ahead first and lead at two and eight seconds, hit 108 of 182. The former leader won 98 of those 108. The lists overlap and use the first qualifying call per round.
- For friendly review, replay only your own view and available teammate information. When the numbers came level, were you already shooting, turning toward a cue, or moving to cover a teammate? Check when support actually arrived. Leave unseen opponents, predicted enemy positions and reconstructed sound bearings out of the advice.

## Sapphire · Look past the first trade

Open `outputs/chimera16/dueldesk_local/sapphire.html` for offline spectator review. Pause when a gun kill puts a side one ahead. Pick the two players most likely to erase the advantage. If the first player falls, identify who still has a line for the next exchange. Reveal the two-second tracks and seven-second log. Only Pair and Late pair require both names.

- [Pair](development/sapphiredeck.csv) hit 132 of 215 first calls across 1,789 eligible rounds. It forecast 66.4% and observed 61.4%, with 83 misses and .45 seconds median lead. Late pair required at least a second to the kill and hit 52 of 211, with 159 misses and 2.09 seconds median lead. [Projected ready aim](development/sapphirerank.csv) got 45 on those same calls. Only seven model hits came at least a second before any new gunfire.
- Aurora–PARIVISION on Dust2, round 20. T4 killed CT4. CT2 shot at +2.359 and killed T2 at +3.062. T4 answered at +3.672 and T won. Compare MOUZ–Spirit on Nuke, round 16. T3 killed CT4 at +.297 and T4 killed CT3 just .062 seconds later. CT5 killed T3 at +.734. CT ultimately won, but the forecast of CT getting the lead back first missed.
- MOUZ–Spirit on Mirage, round 32. CT5 killed T5. The next shot was at +2.531. T1 killed CT5 at +4.766 and CT3 killed T4 at +5.516. This was one of only 17 Quiet hits in 285 calls. The forecast averaged 4.3% with 6.0% observed. Use these clips for reviewing positioning.
- In the separate injury study on Mirage, Falcons–FURIA round 22, T3 hit CT5 for 27 and killed CT5 after 19 ticks. CT2 killed T3 at +2.69 seconds from injury. The projected probability of CT2 restoring the lead rose from 7% to 27%. At a 20% cutoff the study got 22 of 69 names right, only five at least one second early.
- For friendly review, check your own movement and available teammate information during the lull. Could a teammate still help if you moved away from cover? On the friendly early-warning test, 137 of 140 calls at 30% had only one possible friendly player. With multiple candidates at 20%, 51 of 229 first alerts were right, with 178 misses and 2.47 seconds median lead to damage. Keep hidden enemy locations, simulated hearing and spectator forecasts out of advice.

## Topaz · Call the reply twice

Open `outputs/chimera16/dueldesk_local/topaz.html` for offline spectator review. Before revealing the result, call both pairs. Gold marks the possible first casualty and rings mark the second pair. At the equalizer, pause again and revise the second prediction based on who is still alive, where their crosshairs are and who has already fired.

- [Both](development/topazdeck.csv) called 182 of 1,789 eligible rounds at 7%. It got the entire recovery sequence right 27 times with 155 false alarms, 11.1% predicted and 14.8% observed. Median time to the first kill was .55 seconds and to the second 1.50. Five hits gave at least a second before the first kill. None gave a second before the next shot.
- Falcons–FURIA on Mirage, round 17. CT3 killed T5. T4 fired at +.016, CT5 fired at +.156, T4 killed CT3 at +.312 and CT5 traded T4 at +1.781. The model called both kills. CT5 was already firing before CT3 fell. T won the round.
- Falcons–The MongolZ on Mirage, round 11. The forecast gave CT1 killing T2 then T3 trading CT1 35%. T2 killed CT1 and teammate T3 on the same tick at +.906. The numbers did not change. Keep this confident miss in the review.
- In the [fresh read](development/topazrefresh.csv), the first 30% calls per round got 112 of 215 second pairs right across 745 eligible rounds, 50.1% predicted and 52.1% observed. The earlier branch got 78 on those same calls. Median lead was .51 seconds and 22 correct calls gave a full second. This is a separate decision after the tie.
- In friendly review, check whether you were already firing or could cover a teammate from your own view. At 5%, only 63 of 690 first calls named the two allies who exchanged damage with the same opponent. Only 18 of the hits produced a direct trade. Keep unseen opponents, projected sightlines and simulated hearing out of advice.

## Unakite · Change your call at the equalizer

Open `outputs/chimera16/dueldesk_local/unakite.html` for offline spectator review. Prior knows who just died and who tied. Its measurements of all players are older. Read its top pair, then look at the latest paths of the players on the team that lost the lead. Which player could reach the next angle first? Pick both names before revealing the outcome.

- [Pair](development/unakitedeck.csv) made a first call at 30% in 215 of 745 eligible rounds. Fresh got 112 right with 103 false alarms. Prior's first choice got 84 on the same calls. The mean forecast was 50.1% and the hit rate was 52.1%. The median correct call preceded the kill by .51 seconds. Although 22 gave at least a second to the kill, **none** gave a second before the first new shot or gun damage involving either player. At least one of them fired or participated in gun damage sooner.
- **Revised** shows changed top pairs. Fresh got 49 of 102 right and Prior got 17. On Dust2, PARIVISION–The MongolZ round 2, T3 killed CT5. Prior favored CT1 killing T3. Fresh gave T2 killing CT1 93%. T2 fired at +.016 and killed CT1 at +1.375. That gave T the lead, which was gone by eight seconds. T won.
- **A miss** on Dust2, Legacy–M80 round 8. CT3 killed T5. Fresh chose T3 killing CT3 at 72%. Both fired at +.094. T2 killed CT3 at +1.438, which was Prior's top pair. This is a useful pause to distinguish the player exchanging fire from the teammate finishing the fight.
- In the separate [impact review](development/unakitecue.csv), 71 of 84 calls at 50% identified a pair exchanging damage by resolution. Only 53 got the kill right, five with a second of lead. On Nuke, MOUZ–FaZe round 5, CT1 moved about 33 units and turned about 52 degrees between injury and tie. The line was still blocked. The projected opening at +.25 seconds preceded recorded damage at +.3125 and a kill at +1.109. The demo cannot establish CT1's reason for moving.
- **Friendly review.** Ask which teammate you could cover from your own view and whether you were already firing. The [friendly model](development/unakiteview.csv) got 232 of 286 imminent calls right at 50%, with only seven ticks of median warning. Requiring a clear first second gave 105 hits in 633 first calls at 15%, 19.1% predicted versus 16.6% observed, with 2.27 seconds of median lead on hits. Keep all unseen positions, inferred sound sources and spectator calls out of player advice.

## Variscite · Can you move the camera before the first shot?

Open `outputs/chimera16/dueldesk_local/variscite.html` for offline spectator review. Pause at a gun kill and choose two opponents to watch for the next five seconds. Name the pair before guessing which player damages the other first. **Fight** and **Pair** require a full second before either player next fires or takes part in opposing gun damage. Other players can already be shooting. The first opposing gun damage anywhere must be between your two picks.

| First call per round | Correct | Missed | Predicted | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|
| Fight at 30% | 108 | 145 | 36.6% | 42.7% | 1.92 s |
| Pair with direction at 20% | 50 | 142 | 24.4% | 26.0% | 1.92 s |
| Same player finishes at 15% | 40 | 154 | 18.8% | 20.6% | 2.15 s |
| Finishes and survives at 15% | 30 | 106 | 18.8% | 22.1% | 1.98 s |
| Trade at 8%, any timing | 20 | 128 | 10.3% | 13.5% | .09 s |

The [lists](development/variscitedeck.csv) overlap and use separate thresholds. Fight covered 253 of 1,809 rounds. Only 13 hits gave a second before **anyone** fired or exchanged gun damage. In 101 of the 108 hits both selected players were also quiet over the last half second. Of the [145 misses](development/variscitecalls.csv), 19 got the fight with insufficient warning, 51 had another first matchup and 75 had no unique first damage. Of the 142 misses on Pair, 33 got the matchup with the right warning but reversed who hit first.

- **Dust2, Natus Vincere–Spirit round 3.** T1 killed CT2 and fired again at +.094. Look away from that shot. The model put 61% on T2 meeting CT4. CT4 fired at +1.188, hit T2 at +1.391 and finished at +1.500. CT won.
- **Dust2, MOUZ–Vitality round 15.** CT4 killed T4. The model gave T5 meeting CT1 almost the same probability, 61%. CT4 fired again at +.094. No unique first opposing gun damage followed in the five-second window. CT won. Use both examples when judging the confidence.
- **Vertigo, G2–MOUZ round 15.** The directed call was T4 damaging CT4, 34%. T4 and CT4 opened fire at +1.922 and +1.953. T4 dealt first damage at +2.016, converted at +2.422 and lived through the window. T won.
- **Private review.** Stay with the player's own screen. Ask which angle they could cover while a teammate moved, and check the replay for when they actually fired. In the [friendly-only study](development/varisciteview.csv), 107 of 422 first calls at 25% named the correct shooter with the required warning. There were 315 false alarms including 141 early actions. The model averaged 28.6% against 25.4% observed. On hits the median time to anyone firing was 1.89 seconds. Only 54 of those shooters dealt damage and survived the next second or to round end. Anonymous demo reports do not identify what a player heard. Keep spectator positions and inferred opponents out of player advice.

## Wavellite · Who gets interrupted?

Open `outputs/chimera16/dueldesk_local/wavellite.html` for offline spectator review. Pick a fight to watch after a kill. Then name one other opponent who could engage either player first. Ignore fights elsewhere. Reveal the first opposing gun damage involving either of the marked players and use the second camera suggestion to check your read.

The [eight lists](development/wavellitedeck.csv) overlap and take one call per round per threshold. Fight and Pair require a full second before either marked player next fires or exchanges opposing gun damage. Cut off asks whether another opponent gets involved first, with any amount of warning. It uses the model's top Fight pairing at each pause, even below the Fight threshold.

| Call | Hits / calls | False alarms | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|
| Fight at 40% | 99 / 184 | 85 | 46.6% | 53.8% | 1.92 s |
| Pair and first attacker at 25% | 55 / 177 | 122 | 29.8% | 31.1% | 2.05 s |
| Same shooter finishes and survives at 18% | 47 / 194 | 147 | 22.2% | 24.2% | 1.80 s |
| Cut off at 75% | 127 / 162 | 35 | 81.8% | 78.4% | .45 s |

Of the 99 correct Fight calls, 90 involved two players who were also quiet over the previous half second. Only 17 gave a second before **anyone** fired or exchanged gun damage. Trade got 12 of 141 right at 6% with .055 seconds median lead. Use the pause to discuss what was already happening.

- **Dust2, Natus Vincere–Spirit round 28.** After T4 killed CT4, the model gave T2 meeting CT3 67%. T4 fired again at +.234. The marked players first fired at +3.484 and +3.500. CT3 hurt T2 at +3.672, then T2 killed CT3 at +3.891. T won. Try calling who deals damage and who survives separately.
- **Dust2, PARIVISION–The MongolZ round 8.** The model gave T4 meeting CT5 68%. Neither exchanged opposing gun damage in the next five seconds. Keep this miss alongside the similar-confidence hit.
- **Ancient, Natus Vincere–Spirit round 16.** The model gave an interruption of T1 and CT2 a 94% chance. It suggested T4 and CT2 as the alternative. CT3 killed T4 at +.375. CT2 damaged T3 at +1.688. The interruption call worked, but the secondary camera would have missed the player.
- **Friendly review.** Stop before a teammate shoots. Which open angle could you cover from your own screen? In [14,189 friendly views](development/wavelliteview.csv) the 12% rule named a shooter who dealt damage and survived on 89 of 527 first calls. It averaged 14.7% predicted versus 16.9% observed, with 438 false alarms. On hits the median lead to anyone firing was 2.09 seconds. Another teammate fired after 667 of the 3,478 actual qualifying first shooters. Only 79 of those 667 included allied damage to the first shooter's initial target. Keep unseen opponents and spectator estimates out of player advice. A second shot by itself is weak evidence of coordinated cover.

## Xenotime · Who covers the killer?

Open `outputs/chimera16/dueldesk_local/xenotime.html` after running xenotimedeck16. Both teams are visible to the reviewer. Pick the killer’s teammate who will hit the marked rival first. Try Late to allow half a second before the rival’s first exchange. A shot may already be in progress. Compare another series before revealing.

[First calls per list](development/xenotimedeck.csv) cover 1,809 available rounds. Ally at 20% called 674 rounds, averaging 34.7% predicted and 35.0% observed. Of 236 hits only 63 gave half a second before either marked player fired or exchanged gun damage. There were 438 false alarms. Late at 15% got 101 of 465, averaging 21.3% against 21.7% observed. Median lead on hits was .75 seconds and 31 gave a full second. Trade got only 5 of 211. [Reusing Wavellite’s 517 pauses](development/xenotimecalls.csv), React got 177 names right versus 180 originally. Improved probability estimates and wider coverage explain more than changes to the top pick.

- **Mirage, FUT–Vitality round 1.** T3 killed CT5. The model gave T4 damaging CT4 late 50%. CT2 killed T1 at +.719 before T4 hit CT4 at +.844 and finished at +1.453. T4 survived the window. CT still won. Follow the second fight before judging the value of the first.
- **Mirage, Aurora–Natus Vincere round 17.** After CT4 killed T3, the model gave CT3 hurting T1 first 84%. T1 dealt damage at +.234 and CT3 killed T1 at +.422. The finish can make the wrong call look right.
- **Friendly review.** Freeze the replay just after a sound. Which side did you check, and which lane did a teammate still have covered? Separate this from what the spectator camera shows. At 25%, the [friendly forecast](development/xenotimeview.csv) named a shooter with a second of warning on 86 of 287 calls, averaging 27.8% against 30.0% observed. Median lead to the shot was 2.37 seconds. Only 41 dealt damage and survived the following second. A demo report cannot establish whether the player heard it. Keep enemy identities and unseen positions out of player advice.

## Yarrow · Whose turn leads to contact?

Open `outputs/chimera16/dueldesk_local/yarrow.html` after running yarrowdeck16. The spectator sees both teams. Pause half a second after a kill. Which player will turn toward a rival’s side in the next half second, then exchange damage with that rival before two seconds? Use the first named player’s clock. Check who hit first, who finished and who survived as separate questions.

[Turn](development/yarrowdeck.csv) at 10% made 824 first calls across 1,809 rounds. It averaged 15.5% predicted and 17.5% observed with 144 hits and 680 false alarms. Median warning on hits was .70 seconds before either marked player fired or exchanged gun damage. Only 37 gave a full second. [Screen then contact](development/yarrowcalls.csv) at 10% got 127 of 964 with just four giving a second.

- **Mirage, FURIA–Natus Vincere round 11.** After CT2 killed T5, Pivot gave T3 turning toward CT2’s side then engaging 40%. T3 turned left and fired at +1.547. T3 killed CT2 at +1.656 and survived the window. T won.
- **Nuke, Spirit–Vitality round 7.** The forecast gave T1 turning toward CT2’s side then engaging 45%. CT2 killed T1 at +.344, before the turn deadline. T5 killed CT2 at +.422. T won despite losing the first duel.
- **Friendly review.** When you check a sound, which lane remains covered by a teammate? Review only information available from your side. In 704 first calls at 5%, 261 teammates turned toward the estimated report, 127 fired first after at least a second of quiet and 57 did both. Only 25 of those dealt damage and survived. Demo cues cannot establish hearing or intent. Avoid telling the player where unseen opponents were.

## Zeolite · Who breaks the silence?

Open `outputs/chimera16/dueldesk_local/zeolite.html` after running zeolitedeck16. The pause comes half a second after a kill. Both teams appear. Compare T win at the kill and at the pause, using half weight for the damage and encounter updates. Ask what changed in those half-second tracks before calling a player.

[Quiet at 20%](development/zeolitedeck.csv) made 689 first calls across 1,809 rounds. It got 153 right, averaging 25.4% predicted versus 22.2% observed, with 536 false alarms. Median lead was 1.48 seconds before either side fired or exchanged gun damage. Of the hits, 131 gave a full second. Busy got 265 of 847 but gave only .047 seconds median lead.

- **Dust2, G2–Vitality round 5.** After T2 killed CT1 the model gave CT2 hitting T2 after a quiet second 51%. CT2 fired and killed T2 at +2.453. CT2 survived the window and CT won.
- **Mirage, Falcons–FURIA round 20.** A 53% call for CT4 hitting T3 after a quiet second missed. T3 fired at +.516 and CT4 at +.594. CT dealt no unique first damage within five seconds. T won.
- **Friendly review.** If a teammate starts firing, which lane can you hold from your position? Check whether both shots achieved anything. After a quiet second, the 12% rule identified multiple friendly shooters on 60 of 365 first calls, with 305 misses and 1.88 seconds median warning to the first shot. Anonymous reports cannot confirm hearing, shared targets or coordination. Do not use unseen locations in player advice.

## Almandine · Did the angle change the likely fight?

Open local `outputs/chimera16/dueldesk_local/almandine.html` for offline spectator review. Compare T win at the kill, half a second and one second. Pause at one second. Check every living player's heading before revealing the next second of movement and the outcome log. Seven [overlapping lists](development/almandinedeck.csv) take the first qualifying call per round from 1,804 rounds.

- **Inferno, Aurora–FURIA round 4.** After T2 killed CT4, CT3 turning toward T2’s side and exchanging damage scored 41%. CT3 turned left. T2 hit at +.672 and killed CT3 at +1.062. CT still won.
- **Mirage, Aurora–MOUZ round 12.** CT3 turning into contact with T1 scored 35%. T1 fired at +.062. CT3 made no qualifying turn and had no unique first exchange in two seconds. T won.
- **Timing matters.** The 10% turn list hit 112 of 533 with 421 misses. Mean forecast was 14.8% against 21.0% observed. Median lead to either marked player firing or exchanging damage was .703 seconds among hits. Only 34 hits gave a full second. Quick hit 583 of 718 with just .047 seconds median lead.
- **Friendly review only.** When a teammate stops firing, check which lane you can cover while they recover. Review whether you exposed two players at once. Naming a replacement at 10% hit 142 of 1,015 first calls with 873 misses and 2.14 seconds median warning on hits. Keep enemy positions and spectator estimates out of advice. Demo reports cannot confirm perception or a coordinated plan.

## Beryl · Which angle opens next?

Open local `outputs/chimera16/dueldesk_local/beryl.html` for offline spectator review. The [seven lists](development/beryldeck.csv) cover pairs with a projected opening and no clear line either way now. Compare the estimated opening time with actual movement, shots and sampled screens. The 30% delayed exchange rule fired in 680 of 1,096 eligible rounds. It hit 291 times with 389 misses, 42.1% mean forecast and 42.8% observed. Median lead to either marked player's first shot or damage was .641 seconds among hits. Only 46 gave a full second.

- **Mirage, Spirit–Vitality round 20.** After T5 killed CT3, a projected opening at +.75 raised T1 versus CT4 from 60% to 72% for delayed contact. CT4 hit T1 at +.734 and killed T1 at +1.234. T5 traded CT4 at +1.406. T won.
- **Inferno, Aurora–FURIA round 1.** T1 versus CT2 scored 73% for delayed contact. T1 fired at +.047 and damaged CT2 at +.359. The timing missed even though the pairing was right. CT won.
- **Friendly review.** Pause before a teammate gains a view. From friendly movement and available reports alone, pick who might make contact first. Which teammate could respond from cover? In 377 first calls at 35%, 165 named the first observer correctly, 43.8% against 43.2% forecast. There were 212 misses. Median warning to the estimated screen was .375 seconds. Only 11 hits offered a clean second. Use this as a replay exercise. Keep spectator enemy locations out of advice and never imply a player heard a particular sound.

## Citrine · Which friend could help?

Open local `outputs/chimera16/dueldesk_local/citrine.html`. Compare five friendly-only questions, then reveal the event log. The first-view 35% rule called 755 of 3,586 round sides. It hit 293 with 462 misses. Mean forecast 44.8% exceeded observed 38.8%. Median warning on hits was .375 seconds and only 36 gave a clean second.

- Mirage round 17 at tick 146404. CT5 had both report flags and scored 85% against 60% without reports. Estimated view arrived at +.250 and a shot at +.844. CT lost.
- Overpass round 2 at tick 12995. CT4 scored 78% after earlier fire and a possible view. No unique first observer emerged. CT won.

Use friendly spacing to discuss who could help without giving up cover. Reports cannot establish what anyone heard.

## Dolomite · Who can reach the fight?

Open local dueldesk_local/dolomite.html. Look at which friendly player has a route out of cover and who can support them. Check the miss filter before interpreting high probabilities. The side forecast compares the ledger with its kill-path adjustment. Keep any reconstructed enemy information in retrospective review.

* At Nuke R22 tick 191337, T1 had a possible gun report. Adding friendly cover geometry raised the trade estimate from 28.6% to 64.4%. T1 traded at +0.750 s and survived the follow-up window. T still lost.
* Mirage R19 tick 148381 gave CT4 a 59.1% trade estimate. CT2 fell first at +1.078 s. The killer was traded at +1.672 s. CT won. A later recovery misses this specific clock.
* At 10%, 185 of 1,175 first trade calls across 3,155 eligible round sides landed, 990 missed. Mean forecast 18.6%, observed 15.7%. Only 13 correct calls preceded any subsequent gunshot or opposing gun damage by a second. At 25%, next kill hit 285 of 950, including 71 with a second. Use these lists to review decisions after play.
* Nested first-view calibration at 35% had uncertain benefit. At 25% timing calibration improved fixed-call Brier by .00666 [.00319, .01020]. Targeting half a second of warning gave 72 of 410 versus 41 of 377. With 338 misses, the improvement over a direct warning model remains uncertain.

## Epidote · Is a trade worth expecting?

Open local dueldesk_local/epidote.html. Lane and Sidestep refer to hypothetical lines ahead of a fallen teammate. Static walls alone cannot show a safe route through smoke or confirm a rival. Check who could cover a move and whether the round requires it. Friendly sharing is assumed. Sound flags cannot prove hearing.

- Mirage R5 tick 34114. T5 had both report flags and a potential lateral opening. The 59% trade call landed at +1.344 s. T5 survived the follow-up window but T lost.
- Mirage R19 tick 137455. CT5 had fired and also had a lateral opening. The 57% trade forecast missed. CT won without a unique qualifying kill in this window.
- The 10% trade rule fired in 1,182 of 3,155 round sides. Only 183 landed against 999 misses, 15.5% observed versus 19.0% predicted. Just 12 hits preceded new gun activity by a second. The separate early participant model hit 115 of 340 at median 1.20 seconds on hits. Keep these as replay questions.

## Feldspar · Review the second player

Open local dueldesk_local/feldspar.html. Pause before revealing who took damage. Pick the teammate best placed to cover a withdrawal. Look for a clear route, an available weapon and whether covering would expose a second player. Step and Gun flags are anonymous possibilities. Friendly sharing is assumed. Keep reconstructed bearings and actual opponent locations out of player advice.

- Mirage R10 tick 75771. CT2 had a 25.6% return forecast. CT4 fell at +0.188 s. CT2 returned damage at +0.672 s, traded at +1.578 s and survived. CT won.
- Dust2 R24 tick 213597. T5 scored 31.8% for a return. T2 fell within 0.031 s, no unique response followed and T lost. There was little time to act.
- Ancient R24 tick 176541. CT1 dealt the first damage as predicted but only 0.312 s later. Count this as a missed half-second warning.
- Across 3,586 eligible round sides, the 12% early notice rule hit 503 of 2,649 first calls. Mean forecast 16.8%, observed 19.0%, median lead one second on hits. The 5% return rule hit 62 of 704 with 642 misses. Only six hits offered a second before gun activity. Trade and live hit 18 of 482. Treat them as replay questions.

## Garnet · After a wound

Open local dueldesk_local/garnet.html. Pause a quarter second after damage. Check the wounded teammate's remaining HP and which teammate has already fired. Is there time for a second player to help from cover? Each call names the first helper to land damage. Assume friendly information sharing. Possible views and sound reports are estimates. Keep inferred opponent bearings out of player advice.

- Dust2 R16 tick 141836. CT1 had 19 HP. CT5 had fired and had a possible view. The return estimate rose from 69.8% to 82.1% with sensory estimates. CT5 hit at +0.156 s and survived. CT lost the round.
- Mirage R5 tick 41734. CT5 also showed prior fire and a possible view, but a 67.9% call missed. CT won without a unique return in the window.
- Mirage R12 tick 93738. CT1 had 15 HP. CT5 traded at +1.969 s and lived. The two-second deadline leaves only a brief survival check here.

At 30%, first calls covered 680 of 2,976 round sides. The model named 280 helpers correctly, 41.2% against 41.6% forecast. There were 400 misses. Median time to helper damage on hits was .305 s. Only 15 gave a second before the helper's next discharge or damage. Trade and live at 10% hit 83 of 469. Review the misses before treating these as commentary cues.

## Hematite · A late trade can look like an early rescue

Open local dueldesk_local/hematite.html. Pause a quarter second after the wound. Which quiet teammate has time to cover the injured player? Check whether anyone has fired already. Review the first shot and first damage separately before attributing a response to a cue. View changes and sounds are estimates under assumed team sharing.

- Mirage R12 tick 93738. CT1 had 15 HP. CT5 drew a 58.1% new gun forecast. CT1 fell 47 ms later. CT5's first shot traded at +1.969 s and CT won. Only 31 ms remained to check CT5's survival. The trade came too late to save CT1.
- Mirage R16 tick 125930. CT5 was the only remaining helper. A gun report accompanied a 58.7% forecast. No unique return followed. CT3 survived the window and CT lost.
- Mirage R8 tick 56157. T5 had already fired and gained a possible view. A 91.3% unrestricted return call hit after one tick. T5 traded and survived the window but T lost. That lead is too short for advice.

At 10%, new gun calls covered 1,033 of 2,976 round sides. Only 139 hit (13.5% versus 17.8% forecast), leaving 894 misses. Median warning on hits was .844 s to the first shot and 1 s to damage. Only 51 gave a full second to the shot. New gun plus trade and survival at 3% hit 74 of 1,013. Overlapping lists are for offline review.

Before the team's first shot, a separate 25% opening contact screen hit 33 of 115 with 2.58 s median lead and 82 false alarms. In Ancient R32 tick 249531 the forecast picked slot 3. Damage arrived 248 ticks later, death one tick after that and friendly support fire 50 ticks after death. Count whether support arrived in time when reviewing spacing.

## Ilmenite · Check the helper's angle

Open local dueldesk_local/ilmenite.html. Review the first shot separately from the first hit. If a teammate moves to help, who can protect the angle they leave? Estimated sounds and views assume sharing. The review uses the unadjusted name-first model and Hematite's friendly win estimates.

- Mirage R4 tick 23705. T3 had 3 HP. T4 drew a 38.3% fresh response forecast. T3 fell 47 ms later. T4 traded on the first shot at +.531 s and lived through the window. T won.
- Mirage R3 tick 17222. A step and gun report accompanied a 37.6% call on T3. No unique return followed. T5 survived the window and T won.

At 10%, fresh calls covered 999 of 2,976 round sides. There were 137 hits and 862 misses, 13.7% observed versus 14.9% predicted. Hits gave .828 s median warning to the helper's next shot. Only 45 gave a full second. Nested calibration kept 137 hits in 981 calls. At 30%, unrestricted replies hit 296/679 with only .109 s median warning. In the earlier opening study the geometry model named 55/348 correctly with 1.95 s median warning and 293 misses. Keep these prompts in replay review.

Spectator reveal only. Ancient R18 tick 143917, MongolZ versus NaVi. After CT1 wounded T3, CT2 killed likely helper T1 and then T3. The double-loss forecast rose from 38% to 50% with pressure information. Vertigo R7 tick 58324, MOUZ versus G2, shows a counterexample. Despite pressure on T4, T4 traded CT5 one tick after T1 fell. Never put these hidden threats in player advice.

## Jasper · When the next loss comes from another fight

Open local dueldesk_local/jasper.html for spectator review only. Pause a quarter second after a wound. Compare the chance of losing the original pair with the chance that another player falls first. An exchange means each side lost someone in the window. Watch the kill order before calling it a trade.

- Ancient R16 tick 126137. CT1 was wounded. CT5 drew a 54.5% call to fall first with an opposing loss in the window. CT5 fell at +.250 s, T4 at +.625, CT3 at +1.172 and CT1 at +1.969. CT lost.
- Mirage R20 tick 180478. T1 had 28 HP and a 96% forecast to fall first. CT1 fell at +.438 s instead. T won.

At 65%, Linked issued 1,572 first-casualty calls across 2,976 round sides. It got 1,234 correct with 338 misses, 78.5% observed versus 79.9% predicted. Median warning on hits was only .109 s and 25 gave a full second. Outside the original pair, the 15% list hit 206/643 with .242 s median warning. Use these for replay selection.

For player discussion, check whether a helper has cover before counting on a follow-up. Absence of a visible contact gives little reassurance. At 40% estimated pressure the friendly sector model matched the spectator criterion 97/199 times. No helper without potential screen contact triggered even at 20%. A separate opening study found 213 fresh helpers firing within a second across 886 clean exchanges. Only 72 damaged the same opponent and 31 did so before the original participant died. Early alerts named 17/485 helpers, with 1.91 s median lead on hits. Keep opposing views and identities out of player prompts.

## Kyanite · Can a quiet teammate join in time?

Use the local kyanite.html review. Pause 16 ticks after the wound. Check which teammate can cover the wounded player's exit without giving up their own angle. Review the timing before revealing the result. Step, Gun and horizontal sectors are demo estimates under assumed team sharing. Neither perception nor communication was recorded. Side win estimates come from Hematite. Spectator routes, carrier forecasts and unseen enemy positions stay out of the review.

* Mirage R12 tick 93738. CT1 had 15 HP. CT5 was rated 35.2% for a delayed return. CT5 fired and traded at +1.969 s, survived the window and the side won. The side was already rated above 98%. This one trade cannot explain the win.
* Ancient R19 tick 139308. CT3 had 56 HP. Both CT4 and CT5 had estimated gun cues. CT4 rated 44.3%, yet there was no unique return and the side lost. Check the route to support before treating gunfire as an opportunity.

At a 10% threshold, the first delayed-return call per side and round covered 983/2,976 opportunities. The model expected 15.4%, observed 13.9%. Of 137 hits, 48 gave at least one second of warning. Median lead was .859 s and 846 calls missed. The trade-and-live list hit 62/981. Keep these for replay discussion.

In 16,923 quiet off-screen helper cases, 573 took damage before firing. Projecting teammates' views scored .031516 vs .031512 for proximity. A finer sound model failed to separate from wrong-listener and movement controls. At 15%, only 63/325 alerts hit. On Inferno R16 tick 163056 T5 was hit 78 ticks later and fired one tick after that. Event order cannot establish surprise. Opening formation priors from other demos on the same map helped contact Brier by .000195 over 8,261 pauses in team refits. At 10% only 69/377 were correct. Same-map history is a deployment dependency.

## Labradorite · Did help arrive in time?

Pause at +32 in the local labradorite.html review. Compare the first return estimate from the wound with the updated estimate for the same player and horizon. Check who has already fired and which teammate can cover a second angle. Step, Gun and screen labels estimate possible information with assumed friendly sharing. Avoid inferring a specific opponent from those labels.

* Mirage R23 tick 178233. T3 was down to 21 HP. T5 gained a possible view and the return estimate rose from 26% to 62%. T5 traded 0.234 seconds later, then fell and the team lost. Review who could cover T5 after the first shot.
* Dust2 R4 tick 29515. CT4 gained a possible central view. The return estimate jumped from 41% to 73%. No unique teammate return followed and the side still won.
* NaVi–FaZe Mirage R15 tick 104063. At impact the estimated gun direction raised CT1's turn forecast from 31% to 39%. CT1 turned at +32 and traded at +121. In R3 at tick 16370, T5 drew 56% but neither turned sharply nor fired.

Of 2,206 eligible team-rounds, 152 crossed 30% for an already active helper. The model expected 45%, observed 75/152 with 77 misses. Median lead to the next shot capped by damage was just .063 s. For quiet helpers at 17%, 118/541 hit against 27.6% predicted, with .375 s median lead. Only 11/332 delayed trade-and-live calls hit. Keep these for review.

A separate +16 forecast named the closest surviving friendly link at 1.75 seconds with 381/725 correct at 40%, 52.6% observed against 52.9% predicted. The 600-unit static ray ignores smoke and flashes. In 119 paired openings with at least a 300-unit spacing advantage, the closer side returned damage 18 times versus five. This comparison is retrospective. Predicting both opening actors in advance succeeded on just 18/519 first alerts.

## Malachite · Check the second angle

At the wound, pause the local malachite.html review. Pick a quiet teammate. Check their current turn and where they could cover the injured player. The cue labels assume friendly sharing and simulated hearing. The reveal shows outcomes. Nothing establishes intent.

* The MongolZ–NaVi Ancient R12 tick 92676. T2 began turning toward the estimated gun side before T4 died at +23 ticks. T2 crossed 25° at +29, fired at +79 and traded at +98. The team lost. Review who could cover T2 after the shot.
* Ancient R20 tick 153377. CT2 drew 93% for turning toward the report. CT2 turned the other way at .375 seconds. The side won.
* Nuke R17 tick 137538. T2 fired at .500 s, returned damage at 1.031 s and completed a surviving trade at 1.219 s. The team still lost.

At 28% the first turn alert covered 876/1,652 eligible rounds. There were 457 hits against 49.7% expected, 419 misses and .250 s median lead. Surviving trades hit 121/1,057 at 6.5%, 11.4% observed vs 11.0% expected. The 1.188 s median lead measures time to the kill. Only 91 correct calls had a first shot at least half a second out.

In a spectator audit of 1,757 opening fights, 1,101 had a spacing gap of at least 300 units. The closer side returned damage 144 times versus 33. At 20%, 106/275 names hit, only 24 after half a second. Smoke and flash estimates added no clear gain beyond geometry. Nuke R6 tick 49868 shows the available reply. R13 tick 119550 shows the nearby helper exposed and damaged instead. Distance alone cannot establish that moving closer improves the chance of winning.

## Nephrite · Watch the turn before calling the trade

Pause at the wound in local nephrite.html. Identify which quiet teammate is already moving their aim. Check whether finishing that turn leaves them covered. The report and screen flags are demo estimates with assumed friendly sharing. Keep hidden positions out of player guidance.

* FURIA–Spirit Mirage R12 tick 90759. T2 crossed 25° at +24 ticks. T3 died one tick later. T2 gained a possible view at +48, fired at +53, hit at +65 and completed a trade at +78. Check the short gap between possible sight and the first shot.
* PARIVISION–MOUZ Dust2 R2 tick 9794. T4 made a large turn but never fired in the window. Inferno R17 tick 169821 shows another failure. T5 had an 82% turn forecast, fired after .391 s and turned away from the estimated report at .500 s.

At 28% the first turn call covered 434/1,089 eligible rounds. The model predicted 47.8%, observed 225 hits and 209 misses with .250 s median lead. At the later +38 pause, a 15% damage threshold hit 35/149 with just six hits at least a second away. Keep both for review.

Across 9,758 prospective opening pauses, a second teammate facing the same rival helped anticipate another exchange. Its direction remained uncertain. At 10%, only 19/154 first alerts hit with 1.36 s median lead. On Nuke R5 tick 32089 the second teammate dealt damage, while on Dust2 R10 tick 77498 a second teammate took damage. These matchup forecasts require spectator information.

## Onyx · Watch for a second look

Pause at the wound and again 38 ticks later. Which teammate has changed their aim? Can they support the wounded player from cover? Check the first shot separately from the first hit. Treat the gun sector as an estimate. The player may have received a call or anticipated the engagement.

* Spectator review, MongolZ–NAVI Ancient R12 tick 92676. T4 fell at +23. T2 barely turned through +16, crossed 25° at +29 and faced the estimated gun sector at +38. The hit forecast rose from 15.7% to 23.1% with alignment. T2 fired at +79 and completed a surviving trade at +98.
* G2–Vitality Dust2 R15 tick 128210. CT5 made a similar turn and fired at +68 without damaging the original shooter. The model gave 26.1%. Stop before the reveal and consider whether firing actually protected the teammate.

With every tick checked, the 15% damage threshold returned 33 hits and 124 misses against 32 expected hits. Eighteen were surviving trades. Median lead among hits was 26 ticks to a shot and 40 to damage. Only seven hits had a second of lead. Refresh the earlier watch at +38.

Local onyx.html uses the separate sampled-screen network. Its 14% damage threshold covered 135 of 1,069 rounds, with 28 hits and 107 misses. It predicted 36.3% where 20.7% hit. Use it for replay questions only.

A spectator check at +16 found both friends survived the next two seconds in 28/50 fights when only the helper remained exposed, compared with 162/454 when both remained exposed. The adjusted difference was 5.5 points [−11.4, 20.0] after current HP, movement and firing. These examples cannot show that breaking sight would have saved either player.

## Peridot · Start the watch early and revisit it

Pause at the wound. Which teammate can cover the next angle without exposing both players? Reassess the same teammate 38 ticks later. Check their facing, cover and whether they have already fired. The demo cannot tell us who heard the report.

Of 99 early calls still eligible for the update, 18 of 50 retained at 15% hit the shooter, compared with 5 of 49 that fell below threshold. Refreshing reduced Brier from .17355 to .15972. Early calls gave a full second before both firing and damage on 11 successes. Waiting to start at +38 left only one.

* Spectator review, NAVI–FaZe Nuke R12 tick 90838. T4 and T5 aligned and fired one tick apart. T5 died and T4 traded CT4 at +108. The estimate for T4 rose from 26.2% to 37.2%.
* PARIVISION–Vitality Inferno R8 tick 86170. T5 rose from 11.5% to 24.2% but fired at +158, outside the scoring window. Review the option to stay covered before judging the delay.

Local peridot.html uses a separate five-player model. At 15%, quiet damage calls covered 110 of 1,068 rounds with 34 hits and 76 misses. Mean forecast was 24.6% vs 30.9% observed. Median lead was .664 seconds to damage and only six hits had a second of lead. Among all helpers the 5% surviving trade list hit 50/283. Use it to inspect misses.

In a separate spectator review of 135 first sight calls, 109 helpers fired within a second, 62 damaged the attacker and 22 did so before either friend took another hit. Median lead to fire was .17 seconds. Nuke R14 tick 110401 shows a longer opportunity. Slot 5 hit slot 10 after .94 seconds.

## Rhenite · Which teammate has a chance to reply?

Pause 38 ticks after injury. Compare friendly HP, turn size and whether someone is already firing. In local rhenite.html the 15% quiet damage list covered 139/1,068 rounds with 41 hits and 98 misses. Mean forecast was 23.7% vs 29.5% observed. Median lead was .641 seconds. Only six hits were a full second away.

A changing gun sector can come from the listener moving. In 143 of 165 changed-sector cases, freezing the shooter still reproduced a shift. Spectator example, MOUZ–FaZe Ancient R21 tick 146989. A change from 16.64° to 14.96° crossed the sector boundary. CT2 barely turned, hit at +82 and traded at +99. Actual hearing is unknown.

Across 346 exposed one-player leads, tracking which ally covered each rival improved damage Brier from .13927 to .13665. Win gains remained unclear. On Spirit–Vitality Nuke R13 tick 114644, T2 dealt 78 damage but fell at +58 and T lost. Keep rival assignments in spectator review.

## Selenite · Will the reply change the numbers?

Local selenite.html pauses 38 ticks after damage. Review the friendly players' turns and available cues. Compare the chance of a reply with the predicted change in numbers and the round forecast. Reveal to see the sequence. The 15% quiet return-damage list covered 145 of 1,068 rounds. It averaged 24.1% predicted and 29.7% observed, with 43 hits and 102 false alarms. Median lead was .641 seconds. Seven hits allowed a full second. Only 17 of the 43 ended in a round win.

* Dust2 R6 tick 44301. T5 turned 59°, hit back .156 seconds later and fell at .484 seconds. T fell one further behind and lost the round.
* Mirage R18 tick 173295. T4 was already firing. The surviving trade arrived after .938 seconds. The balance improved by one and T won. At a 5% threshold there were 63 surviving trades across 437 calls.

For spectator review only, pause after a team takes a one-player lead. Check who can reach each site and who can replace the nearest defender. Among 1,761 eligible rounds, the first 50% loss warnings averaged 62.1% predicted, with 86 losses and 50 false alarms. Only 27 correct calls allowed at least one second before a unique next death within five seconds. On Falcons–MOUZ Mirage R18 tick 151244, CT lost a player after 73 ticks but another CT restored the lead 13 ticks later by killing a different opponent. CT won. Keep opposing positions, inferred threats and routes out of player advice.

## Tourmalinite · Watch the second responder

Offline spectator review in tourmalinite.html uses both teams' positions. Pause half a second after damage. Compare the players outside the duel and check who can close the gap to the pressured site. At a 30% cutoff, the specialist flagged 525 of 1,433 eligible rounds. It expected 49.4% success and observed 54.3%, with 285 entries and 240 false alarms. In 130 hits the first qualifying sample came at least one second later. Samples are half a second apart. These are review prompts only.

For a separate trade forecast, Monte–paiN Dust2 R16 tick 147522 switched from T5 to T4 after pooling bearings. T4 hit CT4 at +47, lost T2 at +52 and traded CT4 at +76. On MIBR–B8 Ancient R12 tick 83013 the switch from T4 to T1 failed. T1 hit twice but T4 finished CT3 at +83. At 10% only 101 of 600 first alerts succeeded. Keep the hypothetical sources out of player advice.

## Zirconolite · Did the turn leave time to survive?

Local zirconolite.html pauses 38 ticks after the injury and compares personal, shared and updated estimates. No inferred enemy coordinates are shown. The 15% quiet damage list covered 142 of 1,068 rounds. It expected 26.5% success and observed 32.4%, with 46 hits and 96 false alarms. Median lead was .586 seconds and nine hits had at least a second. Only 19 of those 46 rounds were won.

* Mirage R6 tick 59795. T2 turned 90°. The three damage estimates rose from 44% to 53% to 55%. T2 hit at +.766 seconds and fell at +.875. Check whether a second teammate could have helped in that short interval.
* Nuke R2 tick 5601. T5 turned 72° and fired after .594 seconds. Despite a 58% estimate there was no return damage. T lost.

For spectator review, watch how long the escort has before contact. At 45%, 189 of 376 first warnings correctly placed the defender's first exchange one to six seconds ahead. Median successful lead was 2.33 seconds. Among 187 misses, 82 contacts came early and 105 never occurred in time. On NAVI–Vitality Inferno R4 tick 41442, T5 hit CT10 after 2.39 seconds and killed them six ticks later. Keep opposing routes and projected contacts out of player advice.

## Axinite · How much time was left to help?

Local axinite.html compares personal, delayed and instant reports at +38 ticks. Review the friendly turn and timing before revealing outcomes. The 15% quiet damage list covered 139 of 1,068 rounds. It predicted 25.7% and observed 33.8%, with 47 hits and 92 false alarms. Median lead among hits was .578 seconds. Nine had a full second. Only 20 of 47 ended in a win.

* Mirage R6 tick 59795. T2 turned 90°. The delayed model estimated 49% against 35% personal. T2 hit after .766 seconds and fell .109 seconds later. Check whether a teammate was close enough to respond.
* Mirage R18 tick 173295. T4 had already fired before the pause. The next shot came in .031 seconds and a surviving trade followed at .938. The team won. Across the 5% trade list, 67 of 403 calls hit. Only 17 of the hits left half a second before the next shot.
* Dust2 R10 tick 101017. T2 turned 50° and returned damage after 1.250 seconds. The 48% surviving trade call missed even though T won.

Spectator review only. The first 25% directed damage calls covered 1,192 of 1,436 rounds. Predicted 57.3%, observed 684 hits and 508 misses. Median lead was just .172 seconds. For pairs outside the initial duel without recent mutual damage, 135 of 280 calls hit and 29 hits had a second of lead. Never relay opposing positions or projected sight lines as player advice.

## Anorthite · Will the first killer survive?

Local anorthite.html is a spectator exercise. Pause half a second after a wound. Before revealing the outcome, compare who has turned, fired or had a possible cue. Bars show each live player's probability of making the first gun kill and surviving. The first pair list at 25% covered 1,010 of 1,436 rounds. It predicted 47.9% success and observed 484 hits and 526 misses. Median lead was only .203 seconds. In 924 calls the named shooter had already fired within the previous half second.

* Dust2 R4 tick 30041. Outside the initial duel, neither CT3 nor T2 had estimated sight of the other. The model gave CT3 a 52% chance of taking T2 first. It happened 1.656 seconds later. T still won.
* Mirage R11 tick 89817. Both CT1 and T2 had possible sight. Despite a 48% estimate of CT1 killing T2 first, nobody died in the next two seconds.
* Nuke R18 tick 164800. CT5 killed T1 after .062 seconds. T4 traded CT5 at .844 seconds, and T lost. The list predicting both the kill and the killer's death at 4% had only 73 hits in 747 calls. In 376 it named the first pair correctly.

A separate 15% delayed damage test produced 113 hits in 530 calls. Of the 417 misses, 109 had the correct pair hitting too soon. Median lead among hits was 1.016 seconds. Only 60 hits had a full second of lead. These forecasts are too noisy to relay as live warnings.

For friendly review, focus on the turn relative to the available cue. On Mirage R2 tick 12176 a helper turned from 150° off the estimated gun sector to 4°. The kill-and-survive estimate rose from 14.2% to 30.6%. The wounded player fell 18 ticks after injury and the helper traded at +74. Check the timing of friendly support without assuming the report was heard. Keep projected opponents, sight lines and predicted pairs out of player advice.

## Scapolite · Three names in a trade

Local scapolite.html asks who falls first, who gets the kill and which teammate replies. Pause half a second after the wound. Both kills must occur within two seconds and the second must come on a later tick. Use this for spectator review only.

At a 2.5% threshold the model made 774 calls in 1,436 rounds. It expected 6.8% exact matches and got 63 right, or 8.1%. Of the 711 misses, 444 had the wrong opening pair, 246 had the right pair without a gun trade and 21 named the wrong responder. Median lead on hits was .156 seconds to the first death and .797 seconds to the trade. In 55 hits the responder survived, but the responding team won only 23.

* Nuke R18 tick 164800. The model put CT5 killing T1 at 62%, a trade by any teammate at 47% and T2 trading at 37%. CT5 killed T1 after .062 seconds. T4 traded after .844 seconds. The opening was right but the teammate prediction failed.
* Mirage R36 tick 330701. T4 had no recorded discharge in the previous half second and no estimated sight of CT1. CT1 killed T5 at +.094 seconds. T4 replied at +1.109. T still lost.
* Mirage R15 tick 116088. A 28% quiet response call missed. CT3 killed T3 and then T2, the predicted responder, within half a second.

For friendly review, ask which teammate could support the wounded player while staying alive. Check the turn and the time gap before revealing the result. A simulated cue does not prove the teammate perceived it. Keep predicted opposing positions and trade sequences out of player advice.

## Vesuvianite replay review of a potential trade

Use the local vesuvianite.html for spectator review. Pause before revealing the result. Ask which teammate can follow, how quickly the angle can open and which players are still alive after the exchange. A projected open line is a weighted fraction of candidate positions. It cannot tell us whether someone saw or heard an opponent.

At a 2.5% threshold the model called an exact killer, victim and trader in 722 of 1,436 rounds. It got 69 right and missed 653 (9.56% observed versus 6.93% forecast). With the same clocks the current-view model got 65. The opening pair was correct 277 times. In 90 of those a teammate returned the kill, including 21 by a different teammate. Median successful lead was 0.156 seconds to the first kill and 0.797 to the return. Just six successes gave half a second before the first kill. Of 69 correct calls, 62 traders survived the window and their team won only 30 rounds. The quiet list at 1.2% had 46 hits in 860 calls, 814 misses and 0.219 seconds median lead to the opening. This is too noisy for live advice.

- Dust2 round 2, tick 9706. T4's open line to CT3 rose from zero to 26% in the projection. CT3 killed T5 after 0.172 seconds. T3 killed CT2 at 1.156. T4 traded at 1.531 and the Ts won. The intervening kill is another reason to review the full fight.
- Overpass round 7, tick 61361. T3 had no estimated sight of CT5. The line rose from zero to 55%. The full sequence had a 43.8% forecast. CT5 killed T2 at 0.109 seconds, no trade followed and the Ts lost.
- Mirage round 43, tick 385154. CT1 killed T3 at 0.219 seconds and T1 returned it at 0.750. The Ts still lost.

For a player's review, use only their own recording and known teammates. Ask “When your teammate took contact, what information did you have? Could you cover the next angle while keeping a route back?” Keep hidden locations, inferred sounds and projected lines in the spectator view.

## Andalusite asks who can follow at first damage

Open the local andalusite.html as a spectator. Estimate the wounded side's player differential two seconds ahead. Then reveal the sequence. The trade, survival and count estimates are separate and can disagree. Projected openings and sound cues cannot establish what a player saw or heard.

At 5% the first exact sequence alert covered 1,468 of 1,783 rounds. Of those, 193 hit and 1,275 missed (13.1% observed, 11.0% forecast). The current-line pick got 176 right at those same pauses. Median lead among hits was 0.266 seconds to the first casualty and 1.031 to the trade. Only 23 gave half a second to the opening. Of 193 correct trades, 175 traders survived the window and their side won 88 rounds. The quiet list at 2% got 174 of 1,609 right. These results support replay review only.

- Mirage R18 tick 173257. T4 had no estimated line to CT1. Projected positions opened one 33% of the time by weight. CT1 killed T2 after 0.109 seconds and T4 traded at 1.531. The Ts won.
- Vertigo R12 tick 93871. The forecast gave T1 a projected opening of 60% and the full sequence 46%. CT4 killed T3 at 0.359, no trade followed and the Ts lost.
- Nuke R12 tick 108462. CT4 killed T1, T2 and T5 before T4 traded at 1.922. The pick was right but the Ts lost. Review spacing before the second death.

With one second of warning required, the simpler delayed-support model got 70 of 477 first alerts right at 12%, with 407 misses. At a 30% threshold for a C4 drop without prompt pickup, 173 of 368 alerts hit but only 25 hits gave half a second before the drop. Round endings may also prevent a pickup. For player review, stay with known teammate actions and the player's recording. Ask “When your teammate took damage, how soon could you cover them? Who could recover the bomb if the carrier fell?”

## Clinozoisite asks who can fire while the first attacker recovers

Use the local clinozoisite.html for spectator review. Compare projected openings, the active weapon and estimated delay before revealing the next shot. The initiating attacker and first killer can differ. The delay is a demo estimate. A player may switch weapons.

At 5% the exact sequence list called 1,417 of 1,783 rounds and got 201 right, compared with 198 family-only picks at those same clocks. It missed 1,216. Observed frequency was 14.2% against 10.5% predicted. Among hits the median lead was 0.281 seconds to the first casualty and 1.016 to the trade. Just 24 gave half a second before the first casualty. Of 201 returning players, 187 survived the window and their team won 98 rounds. The delayed attacker list got 27 of 399 right. Avoid live calls.

- Dust2 R14 tick 133139. CT5 wounded T1 and next fired after 0.156 seconds. T1 killed CT5 at 0.203 and CT2 traded at 0.281. T3 then killed CT2 at 1.109. The Ts won.
- Mirage R17 tick 133883. The model expected T1 to kill CT2 and CT4 to trade. CT4 killed T1 first at 0.422. The predicted sequence failed even though it identified the threat.
- Nuke R11 tick 89038. The Glock carrier's estimated delay was 62 ticks. The forecast of firing within 16 ticks fell from 66% to 2% with timing. The next shot came after 69 ticks.

For player review, show only personal evidence and known friendly actions. Ask “What was in your hands when your teammate took damage? Could you cover immediately, and who else could hold the angle until you were ready?”

## Zoisite | Review a switch under pressure

In the local spectator replay zoisite.html, freeze half a second after the injury. Compare current and aged weapon estimates for each survivor. Pick the first victim, killer and returning teammate, then reveal their actual firing times. The replay shows the original network probabilities before the exploratory firing cap. The three filters overlap.

At the first 2.5% sequence call in each round, 717/1,436 rounds qualified. The model got all three players right 77 times (10.74% observed against 7.09% predicted, 640 misses). Aging the timers got 75 on the same pauses. Of 309 correct opening pairs, 97 had a return, 20 by somebody else. Median lead on hits was 0.156 s to the opening death and 0.844 s to the trade. Only nine gave half a second before the opening. The trader survived the window 68 times, yet the trader's side won only 32 of 77 rounds. At 1.2%, the quiet filter hit 51/849 and the delayed-attacker filter hit 1/49.

* Mirage R6 tick 49754. CT2 switched from M4A1-S to USP-S and next fired at +0.891 s. T5 killed CT2 at +1.141 s. CT4 returned at +1.969 s. T lost. Review the time spent switching alongside the teammate's first shot at +1.062 s.
* Nuke R18 tick 164800. CT5 killed T1 at +0.062 s. The forecast picked T2 for the return. T4 actually traded at +0.844 s and T lost.
* Dust2 R3 tick 23279. T1's SSG 08 showed a 0.73 s delay. T1 stayed silent through the window, but CT5 killed T4 instead of the predicted T2. CT won.

In the separate helper check with one second before personal action, only 63/864 first alerts succeeded. Median lead to damage was 1.375 s and just 11 successes came while the wounded teammate was alive. Keep the exact identities and enemy clocks in spectator review. For a player reviewing their own POV, check when you started a switch, what cover you had, and whether you told your teammate when you could fire again. The demo cannot tell us what anyone heard or whether changing the decision would have won.

## Piedmontite | Was support early enough?

The local spectator deck piedmontite.html pauses at injury. Pick the ally whose first gun damage in the next half second includes the attacker. Reveal all living players’ firing and damage times. The four lists overlap.

At 35%, 536 of 1,783 eligible rounds triggered. The model got 285 right and missed 251 (52.56% forecast, 53.17% observed). Independent forecasts picked 286 correctly on those same pauses. On hits, median time to ally fire was 0.078 s and to damage 0.156 s. Only 27 gave a quarter second before ally fire. The victim remained alive on 229 hits, 57 became trades, 244 helpers survived the two seconds and 164 sides won. In the delay list 71/139 succeeded. Quiet helpers with estimated step or gun reports hit 40/179 and 77/255 respectively.

* Mirage R17 tick 161133. CT3 hit T4 at +0.062 s. T4 killed CT4 at +0.203 s and CT3 traded at +0.359 s. CT won.
* Overpass R4 tick 27591. CT4 had an 83% forecast but CT5 killed T3 at +0.016 s, before CT4 fired. CT lost.
* Dust2 R1 tick 4535. T5 hit CT2 at +0.469 s, after T1 died at +0.406 s. T4 completed the trade at +1.641 s. T won.

The longer warning study found just 64 hits on 831 calls with 1.59 s median lead. Keep enemy identities and estimates in spectator review. From your own recording, check when you started covering, whether you could fire then and what you communicated. Demo timing cannot establish perception, intent or what would have changed the result.

## Allanite | Review both fights

In the local spectator drill allanite.html, choose the first multiple-line pause per round. Identify the two players on the strongest line, predict which will fall and reveal the entire two-second sequence. A third player can cause either death. Only 569 of 803 selected pairs were the original attacker and victim.

The one-unit penalty got 453/803 exact outcomes right versus 430 previously. Mean confidence was 59.57% against 56.41% observed, with 350 misses. Among 446 correct calls involving a death, median lead was 0.266 s. Just 32 gave a full second. The separate 60% filter across all active fights covered 1,267/1,712 rounds with 913 hits and 354 misses. Filters overlap.

* Mirage R22 tick 171611. CT5 had three open pairs. T5 killed CT5 at +0.188 s. CT lost.
* Ancient R34 tick 265088. The model put 91.3% on CT3 falling alone in the selected pair. Both lived through the window. CT lost.
* MOUZ–Falcons Dust2 R9 tick 67677. CT4’s estimated chance of a separate fight rose from 8.8% to 45.3%. The line to T4 opened eight ticks later. CT4 killed T4 at +37 ticks and CT1 finished T2 one tick later.

In the separate blocked-line test, 55 of 66 alerts anticipated another fight, but only one gave half a second before either player fired. The sound study named the right danger sector on 57 of 464 alerts. Eleven correct calls gave at least a second. Keep opponent identities in spectator analysis. In your own recording, review which direction you turned after a possible cue and whether a teammate could still cover your previous angle. The demo cannot establish what you perceived or why you moved.

## Bastnasite | Was there time to respond?

At the first 30% call per round, the spectator model named the eventual killer and victim within 79 ticks on 843 of 1,079 calls across 1,798 rounds. Requiring the exact time interval left 393 hits and 686 misses. The observed 36.4% was close to the predicted 35.3%, but the median lead on hits was only 0.234 seconds. None gave half a second. Selecting the last interval separately at 9% produced 27 hits in 480 calls (5.6% versus 11.0% expected). Only 14 gave a full second.

* Dust2 R14 tick 133665. CT5 injured T2. The call had CT2 killing T1 in ticks 9–24. It happened at +28, a timing miss. T lost.
* Ancient R5 tick 25337. CT2 killed T2 at +77, inside the predicted late interval. T lost.
* Mirage R5 tick 30559. T4 hit CT2 at +22. CT2 killed T4 five ticks later. An exposed teammate can still win the exchange.

On 7,957 post-kill pauses estimated sound bearings helped predict turn direction. Of 150 alerts, 72 got the turn right and only 13 also met the wider coverage criterion. Keep opponent forecasts in spectator review. In your own recording, check which angle you held before turning, what you could hear and whether a teammate still watched that angle. Demo bearings cannot establish what a player heard, intended or caused.

## Monazite | A delayed death can follow a fight already underway

At a 10% threshold for death in ticks 80–128, the first call covered 1,054 of 1,798 rounds. There were 127 hits and 927 misses, 12.0% observed against 13.0% expected. Median time to death on hits was 1.55 seconds. Only 36 correct calls gave at least a second before both the selected player's next shot and death. Use this for reviewing decisions. The warning rate is too noisy for live advice.

* Mirage R5 tick 47117. CT1 injured T3. The later danger call picked T4 at 25.3%. CT5 killed T4 after 1.766 seconds and T lost.
* Dust2 R11 tick 82879. After CT4 hit T2, the model gave T3 a 37% risk in the late window. Nobody else fell in two seconds. T won.
* Aurora–Natus Vincere, Mirage R2 tick 9304. A player turned 87° right after possible steps and gunfire. Damage arrived from that direction 94 ticks later, on the same tick as their first shot. At 10%, the first non-front sector call hit 139 of 840 times, 16.5% versus 14.6% expected. Just 44 hits gave a second before damage.
* Vitality–Falcons, Inferno R19 tick 170191. T1's estimated risk of a separate fight rose from 3.5% to 19.4%. CT5 killed T1 on the first shot 2.52 seconds later. Of 100 retrospectively selected high-risk cases, 25 met the separate fight target. Only nine named the opponent and damage direction correctly.

Keep opponents and predictions in spectator review. In your own replay, check the interval between your last shot and when you could shoot again. If you turned, listen for the cue and review whether a teammate still watched your old angle. Demo events alone cannot reveal hearing, intent or what a different choice would have changed.

## Euclase | Could the target answer in time?

On the first 35% call against a loaded gun delayed over 33 ticks, the named shooter landed the predicted early hit on 217 of 315 calls across 1,599 eligible rounds. That was 68.9% observed versus 59.2% forecast. There were 98 misses. Median lead on hits was 0.109 seconds. Just one hit gave half a second before either player's next shot. The trade list reached 181 of 865 at a 10% threshold, 20.9% observed versus 14.8% predicted. None of the successful trade calls gave half a second before either player fired.

* Mirage R6 tick 40853. CT5 hit T3 again after 0.109 seconds and killed T3 after 0.406 seconds. T lost. In Ancient R32 tick 249779 the same kind of call on CT4 missed because CT2 killed T3 one tick later.
* Mirage R19 tick 153483. CT2 killed T4 at +0.312 seconds. T5 killed CT2 five ticks later and T won. On Dust2 R13 tick 126881, T3 traded T5 at +1.781 seconds but T lost.
* FURIA–Vitality, Overpass R14 tick 137852. A step occurred 27 ticks before the pause. CT1 turned from −8° to −93° and hit T4 at +180 ticks. The model using estimated bearings picked that flank. Sound counts alone favored the front.
* FURIA–Vitality, Inferno R7 tick 53717. After turning 85° right, a player fired 69 ticks after the pause, killed the original attacker at +75 and survived. At 5%, 69 of 1,075 first trade-and-survival alerts hit. Ten gave a second before personal fire or damage.

A separate forecast required a full second before either participant next shot or took gun damage. Estimating continued quiet given a late hit cut summed error from .102540 to .101185. At 5%, 57 of 900 calls hit across 1,798 rounds, 6.3% observed versus 6.7% expected. Median lead on hits was 1.34 seconds. With 843 misses this is a replay filter only.

Use the pair names and hidden information in spectator review. From your own recording, check when your gun became usable again, what you could see and hear, and which angle a teammate could cover during that delay. A turn following a possible cue cannot establish what a player heard or why they turned.

## Dioptase | Review the second player into the fight

**Spectator replay.** On Dust2, PARIVISION–Aurora R9 tick 83924, a CT closed from 1,026 to 485 route units. Motion raised the forecast of CT-only presence from 36% to 70%. Only CTs arrived and they won. Across 249 first calls on empty sites, 139 were right against 64.2% expected. In 107 cases neither side arrived. A route toward a site is weak evidence of commitment.

* On Nuke, FaZe–MOUZ R10 tick 84791, slot 4 turned 49° away from the estimated fallen teammate marker, fired at +89 ticks, killed the attacker and survived. At 8%, 123 of 999 trade-and-survival alerts hit. Only 13 offered a full second.
* On Mirage, PARIVISION–Falcons R4 tick 40478, T4 stepped three ticks earlier. CT1 dealt 90 at +98 ticks and killed at +104 without return damage. The demo cannot establish whether CT1 heard that step.

For further injury while surviving, the first 35% alert fired in 595 of 1,798 rounds. It hit 193 times, 32.4% versus 38.8% expected. Of 402 misses, 219 died. Among 182 hits with measurable gun damage the median lead was .234 seconds. Excluding both initial participants at 25% gave 41 hits in 155 alerts, with 13 giving a second. Use this for review only.

**Player review.** Pause your own recording as your teammate takes contact. Identify the last cue you could hear or see, the angle you were covering and when your weapon was ready. Check whether your teammate still had cover when you reached the angle. The replay cannot tell us whether entering sooner would have won the round.

## Prehnite | Who can finish before a teammate trades?

Open the local spectator review generated by prehnitedeck16.py. Compare expected remaining HP and death risk, then reveal the sequence. Deaths count as zero HP. The three lists overlap and each starts with the first qualifying forecast in a round.

| Question and cutoff | Calls out of 1,798 | Hits | Misses | Expected | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Which side loses fewer players, 60% | 1,416 | 958 | 458 | 71.2% | 67.7% | .266 s |
| Which player dies, 70% | 1,511 | 1,238 | 273 | 81.8% | 81.9% | .273 s |
| Which quiet player dies, 15% | 1,227 | 349 | 878 | 27.2% | 28.4% | 1.000 s |

Lead runs to the first new death for team calls and the named death otherwise. The favored team won 764 of 958 rounds when it did lose fewer players and 242 of 458 when it did not. Quiet excludes both initial participants, anyone with an estimated opposing view and anyone firing or exchanging gun damage in the prior half second. Just 53 correct quiet alerts gave a second before the named player fired, took gun damage or died.

**Spectator examples**

* Mirage R10 tick 86606. CTs had an 88.8% forecast of fewer new deaths. CT3 killed T1 after .234 seconds. T3 traded after 1.656 seconds, tying losses. CT lost.
* G2–NAVI, Ancient R18 tick 149944. Slot 2 traded slot 7, who had 9 HP, 87 ticks later and survived. The original killer's HP is hidden information. Of 847 first trade calls at 10%, 151 hit and 17 allowed a full second before personal action.
* MOUZ–Falcons, Mirage R1 tick 7026. T5 stepped 17 ticks earlier. CT4 and CT2 hit T5 at +89 and +108. T5 hit CT2 at +126 and died at +127. T4 killed CT2 at +277, outside the two-second trade window. A shared cue estimate cannot establish either CT heard the step.

**Player review.** Check your own ammunition and sightline when a teammate fires. Replay the next second from your recording, noting when you could shoot and whether you could still cover the same angle. A delayed reply can matter even if it misses the scoring window. These observations cannot establish that an earlier shot would have won.

## Hiddenite | Reassess after the first burst

**Spectator review.** In hiddenite.html, call a fatal first opposing gun hit between two and five seconds after impact. Earlier deaths and no later hit are misses. At 8%, the first alert fired in 1,238 of 1,798 rounds. Only 99 hit, 8.0% observed versus 11.2% predicted. Of 1,139 misses, 412 died too early. Median time to a correct hit was 3.08 seconds, but only 41 gave a full second before personal gunfire or damage.

* Anubis R14 tick 121531. CT1 killed T3 after 1.656 seconds, then died on the first later hit at 4.172 seconds. Inferno R6 tick 56692 illustrates a miss. CT3 killed T2 but died to T5 at .766 seconds.
* MOUZ–FaZe, Nuke R16 tick 135791. CT1 advanced with utility while CT4 had a loaded gun. Both had possible access to T1's step. CT4 fired on T2 at +53 ticks, killed T2 at +91 and died at +137. CT1 never fired in the window.
* Spirit–Vitality, Mirage R12 tick 93773. Slot 10 held an AWP at the initial kill and killed slot 4 on first contact 91 ticks after the forecast. Of 286 first 10% alerts for a fatal return hit, 59 hit and ten gave a second before personal fire or damage.

**Player review.** Check your HP after the first exchange. While replaying your own view, mark when your gun was available and when a teammate could cover you. Use the recording to verify audible cues. Demo proximity cannot establish perception or why someone chose an angle.

## Andradite | Can the defender’s teammate answer in time?

Use the offline spectator replay andradite.html. Pause on Mirage round 7 tick 52972. CT2 just injured T2. The model gives 46% to a fatal next hit by CT2 followed by a trade. CT2 killed T2 after 12 ticks and T4 returned the kill five ticks later. T won. Compare Dust2 round 10 tick 73190. The 46% CT2 against T1 trade call failed when T4 killed CT2 first. Review where the supporting player was aiming when damage began.

First calls per 1,798 rounds, with overlapping lists. A 35% fatal threshold gave 788/1,166 correct and 378 misses, 64.4% expected and 67.6% observed. Median successful lead was 0.109 s. Only two successes gave a second before either player fired. Late calls at 8% got 63/676 with 12.1% expected and 11 clean one-second successes. Trades at 5% got 121/900 with 9.8% expected and no clean one-second successes.

For longer lead, inspect MongolZ–Spirit Dust2 round 13 tick 103954. A 79% multi-victim HE call preceded four hits by 1.30 s. Across 20 such calls above 50%, 13 succeeded versus 63% expected. The small sample limits confidence.

Spectator forecasts use unseen positions. Demo sound and visibility estimates cannot tell us what someone perceived. In player review hide the opponent information and ask when the player last had a confirmed cue, whether their teammate could cover the crossing and when their weapon could fire.

## Spodumene | Did support arrive before damage or after the kill?

In the offline spectator deck spodumene.html pause Inferno round 22 tick 229481. CT1 wounded T3. The model gave 68% to timely help. T2 killed CT1 after 41 ticks and CT5 a second later. Contrast Nuke round 18 tick 158038. The same forecast reached 67%, but CT3 finished T2 in 11 ticks and killed T4 as well. On Mirage round 16 tick 128009, T2 finished CT3 in five ticks. CT4 returned the kill after another 27 ticks. That was a trade.

One call per list per round across 1,784 eligible rounds. At 15% the model got timely help right 74/370 times with 296 misses and 28% expected. At 20% it got trades right 88/267 times with 27.5% expected. At 25% either event was right 193/506 times, 38.1% observed and 38.2% expected. Median successful lead was .20 s and none gave half a second before another shot by the attacker or the wounded side.

For a flash review try FURIA–MongolZ Dust2 round 10 tick 104370. Half a second later CT4’s first-shot estimate rose from 28% to 73% with projected movement. At tick +66 CT4 killed T2 and damaged T3. At 50% the list identified 86/128 shooters with 69.7% expected. Only six correct calls exceeded a second. Sixty shooters dealt damage and 31 dealt it first and survived.

Keep hidden opponents on the spectator screen. For player review use the recorded view and audio to mark when vision returned and when a teammate could shoot. Demo flash reports, sound proxies and sightlines do not establish what someone perceived or why they acted.

## Tanzanite | Who fires and who actually gets hit?

In the spectator deck tanzanite.html pause FaZe–NAVI Nuke round 16 tick 134175. CT2 had a 92% forecast to fire first on the receiving side and damage T2. CT2 did so and survived. On NAVI–Spirit Ancient round 13 tick 107407, the model gave CT5 against T3 80%. CT5 fired first for CT but dealt no damage. T3 hit CT5. CT still won.

A 20% cutoff identified the pair on 64/151 first calls with 87 misses across 1,109 eligible rounds. Forecast 41.9%, observed 42.4%. Median successful lead to damage was .45 seconds. Just one gave a full second before any gunfire. Requiring the shooter to beat enemy damage and survive gave 37/161 correct at 10%, 23.3% expected and 23.0% observed.

For player review hide all unseen opponents. Use the player's own recording to check what was audible, when vision recovered and when they could safely shift aim. Demo markers and apparent alignment cannot establish perception or intent.

For an objective check use FURIA–Falcons Mirage round 22 tick 179478. Adding bomb, zone and kit context moved the wounded side’s forecast from 45.8% to 71.0%. All inventory and weapon terms gave 73.3%. They won. Confirm the bomb information actually available to each player before discussing the decision. These model comparisons use spectator information.

## Anatase | Three ways an opener can unfold

Use the spectator deck anatase.html. The first target is the first opponent hurt by the first gun user among the two marked players. Clean requires dealing damage before taking any opposing gun damage and surviving the next 1.5 seconds.

- Legacy–M80 Dust2 round 16 tick 157522. T1 had an 81% pair call against CT4. T1 took damage after 19 ticks and hit CT4 one tick later. Correct target, late response.
- G2–Spirit Mirage round 14 tick 117342. CT3 fired and hit T4 after 14 ticks, took no gun damage during the window and survived. The clean forecast was 52%.
- Spirit–Vitality Nuke round 18 tick 157242. CT2 fired and hit T3 in five ticks, then died seven ticks later. The 53% clean forecast failed.

Across 1,808 rounds the first 20% pair call triggered in 807. There were 333 correct and 474 misses, 41.3% observed against 36.2% expected. Median lead to damage was .61 seconds. Only 32 successes had a full second before either candidate fired or took gun damage. Clean calls at 10% got 238/1,054 right versus 19.9% expected.

For individual review use the player's recording. Mark the first confirmed sound, when the sightline opened and when the player could fire. Keep spectator positions and inferred sound directions out of player advice.

## Brookite | When a lane opens

Use the offline spectator review at `outputs/chimera16/dueldesk_local/brookite.html`. Compare the two candidates, inspect the live roster and reveal the first estimated view, gun events and survival. Each list takes its first qualifying call per round from 1,808 eligible development rounds. Lists overlap. A tied first view credits either matching pair. The combined call requires the viewer to shoot first of the two and damage that rival first, in either order relative to the view.

| Call | Coverage | Mean forecast | Hits | Misses | Median lead on hits | Hits with ≥1 quiet second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First view ≥35% | 39.3% | 56.9% | 413/710 | 297 | .375 s | 34 |
| First view at 1–1.5 s ≥8% | 30.6% | 10.6% | 47/553 | 506 | 1.25 s | 41 |
| View and opening hit ≥15% | 42.8% | 29.7% | 240/773 | 533 | .25 s | 13 |

Lead runs to the estimated sightline. Quiet lead ends earlier if either candidate fires or takes gun damage. Keep these in replay review. The late list was overconfident and the combined calls usually left little time to react.

- NAVI–PARIVISION Inferno R8 tick 74646. The combined pick T3 → CT2 had 84%. The first estimated view came at +.25 s. T3 opened among the pair, damaged CT2 and T won.
- MOUZ–Vitality Mirage R5 tick 35919. The 93.1% view pick CT5 → T2 missed even though CT5 fired first and hit T2. Brief exposures between samples and obstructed hits can separate these labels.
- In the separate smoke study, 18 of 29 calls above the 50% threshold landed, six came early and five never arrived. Median successful lead was 2.15 s, with only nine giving a second before linked gunfire and beating all other damage. Spirit–MOUZ Mirage R4 tick 35473 had a smoke aged 18.53 seconds. The delayed estimate rose from 41.3% to 50.4%. First hit came 78 ticks later and the kill at +97 carried a through-smoke flag.

For a player debrief, hide opponents and spectator odds. Ask which friendly angle remained covered during the move, and whether a teammate could have traded before the next exposure. Demo sounds and camera estimates cannot establish what the player heard or saw.

## Benitoite | Replay the return kill

Open `outputs/chimera16/dueldesk_local/benitoite.html` for spectator review. Compare predicted gun death risk with equipment and health, then reveal the kill order. All living players participate. Lists take the first qualifying call per round and overlap across 1,808 eligible rounds. Lead runs to the named victim's death. Trade requires the killer to fall within 1.5 seconds after that death and within three seconds of the pause.

| Call | Coverage | Mean forecast | Observed | Misses | Median lead on hits | Hits with ≥1 s before any death |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kill ≥40% | 47.2% | 53.9% | 495/854 | 359 | .39 s | 59 |
| Kill and survive ≥25% | 66.6% | 38.7% | 504/1,204 | 700 | .53 s | 105 |
| Kill then traded ≥5.5% | 34.5% | 8.2% | 59/623 | 564 | .38 s | 7 |

- G2–NAVI Dust2 R15 tick 127371. The model gave T3 killing CT2 and getting traded 19.6%. T3 killed CT2 after .09 s. CT5 returned it at .45 s. T still won.
- Falcons–PARIVISION Dust2 R1 tick 5098. The same type of call got 28.1%. The predicted victim CT1 killed T3 instead at .17 s.
- G2–MOUZ Inferno R22 tick 206210. CT1 killed T3 at .08 s, then the named T2 at .98 s and survived the window. T lost. A successful forecast may skip an earlier fight.

Treat trade calls as prompts for rewinding footage. Their short lead and high miss rate make them poor live warnings. For player review use the player's recording and ask when they could cover the teammate's route and whether a flash or reload delayed the return. Omit spectator positions and inferred threats. Reported sounds and estimated sightlines cannot establish perception.

## Iolite | When the objective changes the odds

NAVI–Spirit Dust2 R16 tick 159060. T were down 4v5 with the bomb drawn in the site. Pressure gave T 50.9% against 24.4% from the older model. They planted 2.9 seconds later and won. The estimates use spectator information. Several model changes contribute to this difference.

Open `outputs/chimera16/dueldesk_local/iolite.html` to review seven intervals of movement and reported activity for living players. Reveal the next 4.5 seconds. The deck uses the original timing model and Benitoite win regression with and without expected action counts. Each list takes one qualifying call per round among 1,808 eligible rounds. Lists overlap.

| Named kill | Coverage | Forecast | Hits | Misses | Median lead on hits | Hits with ≥1 s of initial gun silence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untraded in 1–3 s ≥12% | 68.1% | 16.5% | 198/1,231 | 1,033 | 1.58 s | 70 |
| Also first death ≥8% | 68.4% | 11.5% | 156/1,236 | 1,080 | 1.55 s | 68 |
| Kill followed by trade ≥7% | 23.8% | 10.1% | 45/430 | 385 | .33 s | 0 |

Lead runs to the named victim's death. Silence means no reported gunfire or opposing firearm damage by either side for the first second after the call. False alarms remain frequent.

- FaZe–MOUZ Overpass R20 tick 173542. CT3 killed T2 at +1.64 s, first and untraded, after a 28.5% forecast.
- FaZe–MOUZ Ancient R16 tick 111355. The named CT2 → T1 happened at +.88 s, too early for the 26.7% delayed forecast.
- G2–MOUZ Inferno R22 tick 206178. After T2 killed CT4, CT1's estimated obstruction cleared and aim narrowed to 1°. The separate trade forecast increased from 16.9% to 63.0% in .25 s. CT1 hit T2 at +20 ticks, killed T3 at +37 and returned the kill on T2 at +95.

For a player debrief, review their own recording for the moment smoke cleared and the first safe return angle. Keep hidden players and inferred sound sources out of player guidance.

## Sugilite | Moving together before the plant

Open `outputs/chimera16/dueldesk_local/sugilite.html` to inspect movement, equipment, health and the possible plant outcomes. The focus is the site with higher combined T proximity at the pause. Check the first call in each list per round. Lists overlap across 1,777 eligible preplant rounds.

| Call | Coverage | Mean forecast | Hits | False alarms | Median time to scoring |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advance together ≥80% | 43.1% | 87.6% | 662/765 | 103 | 1.50 s |
| Join ≥50% | 14.9% | 63.3% | 161/265 | 104 | 1.50 s |
| Contested arrival ≥20% | 14.2% | 36.4% | 102/253 | 151 | 1.50 s |
| Plant at other site ≥25% | 17.2% | 34.4% | 98/305 | 207 | 42.35 s |

The first three timings are measured to the evaluation frame. Players may already be moving. Plant time measures completion on correct calls only. The deck's win comparison uses the two heads of the plant model.

- MOUZ–Spirit Mirage R32 tick 290581. T1 went from 662 to 383 route units and T4, carrying C4 at the trigger, from 817 to 493. Both joined on the left. The plant followed after 18.64 seconds. CT won.
- Aurora–MongolZ Dust2 R1 tick 10427. T1 had a flash report and remained 638 units from the right site despite a 90.4% Join forecast. T5 closed from 574 to 227. The plant followed at +9.62 seconds. A good team forecast can still name the wrong mover.
- Aurora–PARIVISION Dust2 R2 tick 14078. The right-side alternative received 68.4% and the plant came 31.28 seconds later. NAVI–Spirit Dust2 R10 tick 91124 had an even higher right-side estimate, 72.2%, and ended without a plant.

For a player debrief, use the player's view to identify the first moment they could follow a teammate and where they could stop to cover a return. Keep unseen players and spectator odds out of the advice. A demo flash or sound report cannot confirm perception.

## Kornerupine | Will a teammate be there at the plant?

Open dueldesk_local/kornerupine.html for offline spectator review. First threshold crossing per round per question, out of 1,777 eligible preplant rounds. Lists overlap. Median lead to the plant uses hits only. Gun contact, clean damage and trades are scored after plant.

| Call | Coverage | Mean forecast | Hits | False alarms | Lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supported at plant ≥65% | 27.6% | 75.7% | 371/490 | 119 | 8.34 s |
| Also an opponent nearby ≥20% | 21.0% | 26.3% | 84/374 | 290 | 6.20 s |
| Gun contact ≥15% | 21.9% | 18.1% | 63/390 | 327 | 7.78 s |
| Clean damage ≥8% | 9.9% | 9.4% | 17/176 | 159 | 4.81 s |
| Death traded ≥1.5% | 3.7% | 1.9% | 0/66 | 66 | — |

Use support for review. All 490 calls named attackers. Of the 119 misses, 56 had no plant and 29 saw another player qualify instead. T won 321 of 371 hits and 76 of 119 misses. These groups began with different strengths. Keep the rare trade list for error analysis only.

- MOUZ–Vitality Dust2 R6 tick 44996. T1 carried C4 at the trigger and had a step report. T2 had fired and T3 had a step report. At +8.33 s the bomb went down by T1 with T2 and T3 at 466 and 522 units. The 94.9% call hit.
- MongolZ–Vitality Mirage R16 tick 138040. T5 had C4 at the trigger and was 569 route units from the focus. An 88.7% call missed. T won without planting.
- PARIVISION–Spirit Ancient R12 tick 102243. In the separate approach study all five attackers reached range by +5 s. T3 and T2 fell at +5.80 and +6.22 s. No plant followed. The two-stage forecast hit 221/327 at 50% vs 211/327 direct, with median 9.23 s lead on hits.
- FUT–Astralis Mirage R1 tick 8515. In the postplant study CT2 reached contact at +3.14 s and CT4 followed 0.58 s later. The first 50% backup alert hit 44/72 but captured only 44 of 278 positive rounds.

For player review, replay from their own camera. Pause as the carrier commits, identify which teammate is available to cover, and check whether the player can keep the approach in view through the plant. Keep spectator positions and probabilities out of the call. Demo reports cannot establish perception or intent.

## Danburite | Can someone answer the next kill?

Open dueldesk_local/danburite.html for spectator review. The first three bars show how the preplant phase might end in eight seconds. The last shows the chance it continues. Select a player metric and reveal the first gun casualty and reply. Thresholds and the direct casualty head were selected in development. Each list takes one first alert per eligible round. Lead is to the death on hits.

| Call | Coverage | Mean forecast | Hits | Misses | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untraded ≥60% | 20.1% | 68.6% | 254/358 | 104 | 0.45 s |
| Untraded in 2–8 s ≥20% | 24.7% | 25.3% | 118/439 | 321 | 3.78 s |
| Traded ≥10% | 12.1% | 12.6% | 26/215 | 189 | 0.30 s |
| Trigger carrier untraded ≥35% | 17.3% | 49.8% | 156/308 | 152 | 0.73 s |

Only 73 of 254 high-confidence hits gave a full second. In 311 of 439 delayed alerts the selected player was already alone, including 90 hits. The defender rotation study gave 80/177 hits at 30% under quiet conditions with only remote reports. Of these, 67 first crossed 75 units at least a second later.

- Falcons–Vitality Mirage R18 tick 145431. CT3 killed T5 after 0.33 seconds. The reply followed 1.03 seconds later. CT still won.
- Falcons–FURIA Mirage R1 tick 2148. T4 had the C4 at the trigger and a flash report. Despite 77% estimated untraded risk, T4 killed the 1 HP CT5 after 0.92 seconds. The plant came after 27.84 seconds.
- FURIA–Vitality Inferno R4 tick 28766. In the separate approach study the model gave 89.5% to contact and failed planting. T1 traded CT4 within 0.22 seconds of T4's death, recovered the bomb and planted at +11.17 seconds.

Player debrief should use only the player's perspective. Pause before committing, check where the nearest teammate can cover the crossing, and identify who could recover the bomb. Keep hidden positions and model odds in spectator review.

## Sinhalite | A return kill and a recovery can be different jobs

Open dueldesk_local/sinhalite.html for spectator review. First crossing per round per question. The pickup list covers 667 rounds with a carrier drop still open at the pause. The remaining lists cover 1,777 rounds with at least one opportunity to respond. Timings on hits start half a second after the original kill.

| Call | Coverage | Mean probability | Hits | Misses | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named pickup within 5 s ≥30% | 21.3% | 43.3% | 64/142 | 78 | 1.89 s |
| Return kill within 1.5 s ≥18% | 42.4% | 32.8% | 292/754 | 462 | 0.44 s |
| Clean damage ≥30% | 24.0% | 40.0% | 193/426 | 233 | 0.22 s |
| Hit the shooter ≥55% | 26.1% | 67.2% | 321/463 | 142 | 0.23 s |

The pickup forecast gave at least a second of warning on 52 hits. Only 34 return kills met that standard. Treat fast responses as replay explanations.

- Vitality–NAVI Inferno R4 tick 41798. CT2 killed T3. T4 traded at +0.16 s, retrieved at +1.47 s and planted at +6.77 s. At the later pause in the deck the trade had already happened.
- NAVI–Spirit Dust2 R14 tick 125882. T3 retrieved at +0.09 s and T5 traded at +1.31 s. The two-second update gave T3 52.2% to plant. No plant followed.
- PARIVISION–Vitality Inferno R7 at 75 seconds. CT5 rotated but CT1 took damage 3.70 seconds later and died without a recorded reply.

For player review, use the player's own camera, public objective information and actual team calls. Check who can retrieve while a teammate covers and whether the covering player can still see the crossing. Keep the model's hidden positions and threats in spectator review.

## Petalite | Did help come before the player fell?

Open dueldesk_local/petalite.html to compare per-player risk and reveal the first hit and reply. Each list takes the first qualifying forecast per round among 1,777 rounds. Only players with another living teammate can be selected. Median lead measures time to the hit among correct calls.

| Forecast | Coverage | Mean forecast | Hits | Misses | Lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unanswered hit at 1–5 s, observer ≥40% | 16.8% | 43.2% | 138/299 | 161 | 2.15 s |
| Same, team estimates ≥38% | 16.9% | 41.9% | 102/301 | 199 | 2.33 s |
| Named victim and responder ≥15% | 15.9% | 18.4% | 65/282 | 217 | 0.22 s |
| Named reply within 0.5 s ≥9% | 8.8% | 11.8% | 29/157 | 128 | 0.19 s |

The team forecast overestimated risk on selected calls. Among 65 correct named replies, only six preceded the hit by at least one second and 16 victims survived the response window. Use these for replay explanation.

- MOUZ–Vitality Nuke R1 tick 2886. CT2 was hit at +3.06 seconds. CT1 answered at +4.09. The unanswered forecast missed. CT2 still fell and CT won.
- MongolZ–Vitality Dust2 R16 tick 141089. CT4 hit T2 almost immediately. T5 replied at +0.66 seconds. The model got the name right and missed the half-second cutoff. T2 died and CT won.
- Spirit–MOUZ Dust2 R6 at 80 seconds. CT5 closed toward CT1 by 106 units within a second. CT1 took damage at +3.66 and CT5 answered at +4.19. In NAVI–Spirit Dust2 R5 at 110 seconds, CT4 also moved early but answered after CT1 died.

For player review, pause on the teammate's screen before the crossing. Check where the pair can both see the same lane and whether the front player has cover while waiting. Use only visible geometry and verified communications. Keep hidden enemies, spectator odds and inferred sounds out of advice.

## Scheelite | Did a teammate actually cover the crossing?

Open dueldesk_local/scheelite.html for spectator review. Compare each player with their closest rival and reveal who took opposing gun damage first. A safe call names the teammate hitting that rival first and requires the player to survive without opposing gun damage another 1.5 seconds or through round end. Facing means a clear projected line within 30 degrees of the ready rival’s aim. Each list keeps its first qualifying call per round among 1,777 rounds.

| Call | Coverage | Mean forecast | Hits | Misses | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Facing, named safe ≥25% | 15.4% | 45.6% | 101/274 | 173 | 0.30 s |
| Named safe at 1–5 s ≥30% | 14.4% | 34.3% | 66/256 | 190 | 1.59 s |
| Facing, player hit first ≥60% | 25.5% | 74.3% | 341/454 | 113 | 0.22 s |
| Named safe ≥70% | 23.6% | 80.7% | 335/420 | 85 | 0.17 s |

Only five of the 420 high-confidence calls met the facing condition. The delayed calls were overconfident and none met it. Avoid crediting a save from these scores.

- FURIA–Vitality Nuke R10 tick 67502. CT3 hit T3 at +2.70 seconds. CT4 stayed safe. The model correctly named the scorer, but the projected lane never showed immediate danger to CT4.
- Aurora–NAVI Mirage R4 tick 24332. T3 was expected to hit CT5 after a second. T4 got there at +0.81 instead. T2 stayed safe.
- MOUZ–FaZe Nuke R14 at 85 seconds. CT2 fired and hit a possible step source at +2.05 seconds. Both defenders survived. In NAVI–FaZe Nuke R5 at 25 seconds, CT2 fired at +1.81 and fell at +2.28 without a teammate answering in two seconds.

For player review, pause before the crossing and check which angle the teammate can cover from their screen. Ask what was communicated and whether there was time to wait behind cover. Keep inferred sounds, hidden positions and spectator odds out of advice.

## Apatite | Can a teammate trade the next kill?

Open dueldesk_local/apatite.html. Review the first qualifying forecast per round in each list among 1,777 preplant rounds. All lists are for spectators. Even the team list chooses between both sides. Lead is the median time to the first opposing gun kill on correct calls.

| Forecast | Coverage | Mean forecast | Hits | Misses | Lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact pair ≥50% | 28.4% | 63.7% | 338/505 | 167 | 0.30 s |
| Exact pair untraded at 1–3 s ≥17% | 21.1% | 21.0% | 65/375 | 310 | 1.47 s |
| Pair and subsequent trade ≥8% | 17.6% | 11.7% | 36/312 | 276 | 0.26 s |
| Team model names killer ≥30% | 32.4% | 37.6% | 228/575 | 347 | 0.36 s |

Only 25 of the 338 correct pair calls provided a full second of lead. Trade predictions were close in aggregate and frequently wrong individually. The winning side included the original shooter in only 16 of the 36 correct trade calls.

- G2–Vitality Anubis R14 tick 121564. T3 killed CT2 at +0.25 seconds. CT1 traded at +1.14. CT won.
- Falcons–FURIA Mirage R16 tick 125486. The forecast put a 42% chance on T3 killing CT1 and being traded. The kill came at +0.27, T3 survived the window and T won.
- G2–Spirit Nuke R16 at 80 seconds. CT3 turned 32 degrees toward a possible step direction. CT4 hit the emitter 1.56 seconds after the pause. The CTs still lost.

For player review, freeze before the peek. Check which teammate can see the same angle, whether their gun is ready and how long it takes them to reach the opening. Ask what was called. Keep unseen opponents, inferred sounds and spectator forecasts out of advice. The replay cannot establish what a player heard or whether waiting would have changed the round.

## Lazulite | Look past the trade

Open dueldesk_local/lazulite.html for spectator review. Each call requires the opening side to lose fewer players over five seconds. Late means the first gun kill comes after at least one second. Quiet also requires a second before any gun shot, opposing damage or death. Gate predicts this quiet period first. Each list uses its first qualifying forecast per round among 1,777 rounds. Median leads use correct calls only.

| Call | Coverage | Forecast | Hits | Misses | To action | To kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact pair ≥45% | 20.9% | 55.6% | 206/372 | 166 | 0.08 s | 0.30 s |
| Late pair ≥20% | 20.4% | 25.0% | 77/363 | 286 | 0.95 s | 1.91 s |
| Quiet pair ≥10% | 19.3% | 12.8% | 45/343 | 298 | 1.55 s | 2.59 s |
| Gate quiet pair ≥10% | 33.7% | 13.6% | 66/599 | 533 | 1.59 s | 2.16 s |
| Team quiet shooter ≥8% | 18.2% | 9.1% | 27/324 | 297 | 2.22 s | 2.66 s |

Only three of 206 correct ordinary pair calls had a full second before action. Gate found more quiet pairs and overestimated success. Even choosing the strongest team forecast across both sides requires spectator data.

- MOUZ–FaZe Nuke R15 tick 126614. CT4 killed T5 at +3.08. CT2 killed T3 at +4.08, seven ticks before T1 traded CT4. The CTs gained a player and won.
- MOUZ–Vitality Dust2 R19 tick 147068. Action began at +3.38. CT3 killed T3 at +3.78. The CTs lost nobody in the window and won.
- Aurora–MongolZ Inferno R16 tick 162900. Gate assigned 44.1% to CT1 killing T4 after a quiet second and the CTs gaining. Action began at +2.14 but there was no opposing gun kill in time. CT still won.

For player review, pause before the second teammate swings. Check whether they can cover the return angle from their own screen and whether someone else already owns that angle. Ask what was communicated. Keep hidden enemies and inferred sounds out of advice.

## Cerussite · A route to the fight

Use cerussite.html for spectator review. Every list takes the first qualifying call per round across 1,777 preplant rounds. Each pair forecast also requires the killer's side to lose fewer players by five seconds. Leads are medians on hits. A quiet second excludes shots, opposing damage and deaths.

| Call | Coverage | Mean forecast | Correct | Misses | To action | To kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair ≥45% | 9.4% | 50.6% | 104/167 | 63 | 0.08 s | 0.30 s |
| Two quiet seconds ≥5% | 17.4% | 6.5% | 24/309 | 285 | 3.09 s | 3.42 s |
| One quiet second ≥10% | 20.4% | 12.7% | 41/363 | 322 | 1.64 s | 2.23 s |
| Gate one quiet second ≥10% | 35.2% | 14.0% | 74/625 | 551 | 1.73 s | 2.29 s |

Only three correct ordinary calls left a second before action. Use longer forecasts to pick camera angles. False alarms make them unreliable announcements. For the easier task of naming either direction without requiring a player gain, the separate quiet-pause model got 109 of 757 first calls at 10%, with 3.19 s to action on hits.

- FUT–Astralis Mirage R16 tick 146643. Two candidate fights were 428 and 420 units apart by straight range, yet the routes were 914 and 690. The route model switched to T1 and CT1. T1 hit CT1 at +195 ticks and killed at +200. CT won the round.
- FURIA–Vitality Ancient R20 tick 156814. The model gave CT5 killing T1 after a quiet second and keeping a gain 25.9%. Action began at +1.47 s. T1 killed CT5 at +2.08 s and T won.
- NAVI–Spirit Dust2 map 2 R23 at 50.61 s. CT1 and CT3 stood 472 and 438 units from injured CT5. Estimated travel to a clear line was 55 and 1,643 units. CT1 hit the attacker 3.78 s later. CT3 took damage. Across first alerts requiring a quiet second, naming the helper succeeded 130/998 times vs 133 for the nearest helper.

For player review, pause on a teammate taking damage. From your own screen and calls, identify the first angle you can cover, which teammate can cover your approach, and where you could fall back after shooting. Review actual utility and communications before interpreting a turn. A demo sound event alone cannot tell us what the player perceived.

## Cassiterite · Read the second fight

Use cassiterite.html for spectator replay. Each list takes one first call per round across 1,777 rounds. Forecasts name the shooter and victim within five seconds. Leads are medians on hits.

| Call | Coverage | Forecast | Correct | Misses | To action | To named kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First pair ≥45% | 38.8% | 59.0% | 413/689 | 276 | 0.08 s | 0.34 s |
| Second pair ≥10% | 46.1% | 15.5% | 129/820 | 691 | 0.08 s | 1.44 s |
| Second kill trades the first ≥4% | 52.4% | 7.8% | 90/932 | 842 | 0.09 s | 1.30 s |
| Same side scores again ≥6% | 42.0% | 10.4% | 85/747 | 662 | 0.08 s | 1.70 s |
| Same shooter scores again ≥3% | 51.0% | 6.1% | 62/906 | 844 | 0.08 s | 1.70 s |

Of 129 correct second calls, 95 led the kill by a second and only four led the action by a second. For an earlier camera choice, the separate smoke-aware quiet model got 57/290 unordered pairs at 20%, below the 26.3% forecast, with 3.17 seconds to first action on hits. Avoid announcing a specific outcome.

- G2–Vitality Dust2 R6 tick 37134. T4 and CT3 were 1,357 units apart with potential lines after 89 or 290 units of travel. They overtook a pair only 606 units apart. CT3 hit T4 at +232 ticks. T4 killed CT3 seven ticks later.
- FUT–Vitality Mirage R2 tick 13145. CT2 killed T5 at +0.14 s and T2 traded at +1.06 s. Both teams lost one player in five seconds. CT won.
- NAVI–Spirit Dust2 R17 tick 151667. The model gave T5 killing CT1 second 48.5%. CT1 killed T2 and then T5 at +1.58 s. CT won.

For player review, pause on the first teammate taking damage. Check who can cover the angle from their own screen and who would have to cross another lane. Review actual calls, flashes and smoke before judging a delayed response. Estimated reports cannot establish what a player heard. Keep opponent positions in the spectator review.

## Chrysoberyl · How much warning did the call give?

In chrysoberyl.html, each list takes the first qualifying spectator call per round among 1,777 preplant rounds. Quiet means no shot, opposing damage or death before one second. Leads are medians on hits.

| Pair call | Coverage | Forecast | Correct | Misses | To action | To named kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Second ≥10% | 49.6% | 15.6% | 133/881 | 748 | 0.08 s | 1.55 s |
| Quiet second ≥2% | 28.0% | 2.7% | 9/497 | 488 | 1.47 s | 2.58 s |
| Quiet first ≥8% | 57.8% | 12.4% | 126/1,027 | 901 | 1.83 s | 2.30 s |
| Trade ≥4% | 55.3% | 7.8% | 88/982 | 894 | 0.09 s | 1.36 s |

Only six ordinary second-pair hits allowed a second before action. Of the 497 quiet second calls, 264 misses had action too soon. Use these forecasts for replay selection. They remain unreliable as predictions to announce.

- G2–MOUZ Vertigo R1 tick 5800. T4 killed CT1 at +1.55 s. CT2 killed T1 at +1.83 s. CT3 traded T4 at +2.59 s. The second kill and the trade came from different teammates. CT sustained the gain and won.
- G2–Spirit Nuke R6 tick 50568. A quiet CT2–T5 second kill got 6.7%. Action started at +0.36 s. CT3 got both kills.
- MOUZ–FaZe Overpass R12 tick 98791. CT3's AK hit T4 for 28 HP. T4 answered with an AWP kill 14 ticks later.

For player review, check the weapon in hand, the firing lane and the route back to cover. Across 3,479 injuries with two quiet nearby helpers, ranking by clean reply chance minus exposure selected 86 unanswered hits vs 121 when prioritizing contact. Clean replies were 121 vs 123. Durable gains remained uncertain. Check actual communications before attributing a turn to a sound. No observed ranking shows what would have happened if a different helper had swung.

## Diaspore — separate the hit, the kill and the round

Open the local spectator review at `outputs/chimera16/dueldesk_local/diaspore.html`. Compare active weapons, HP and the chance of each living player figuring in the next exchange. Reveal to see first gun damage, kills, trades, the casualty margin and the eventual winner. Lists overlap. Each takes its first threshold crossing in each of 1,777 eligible rounds. Lead is measured to the event on correct calls.

| Call | Correct / called | Misses | Forecast / observed | Median lead | Correct with a quiet second |
| --- | ---: | ---: | ---: | ---: | ---: |
| First hit ≥40% | 563 / 1,007 | 444 | 56.4 / 55.9% | .22 s | 13 |
| Same-tick kill ≥18% | 98 / 355 | 257 | 23.4 / 27.6% | .19 s | 4 |
| Later conversion ≥18% | 234 / 828 | 594 | 26.2 / 28.3% | .55 s | 7 |
| Reversal ≥8% | 46 / 622 | 576 | 11.1 / 7.4% | .56 s | 1 |
| Quiet then kill ≥10% | 109 / 798 | 689 | 14.4 / 13.7% | 2.17 s | 109 |
| Kill and hold ≥40% | 204 / 363 | 159 | 47.0 / 56.2% | .36 s | 7 |

A quiet second excludes shots, opposing HP damage and deaths before tick 64. Holding means a positive casualty swing at five seconds. Of 204 correct holds, 193 had the shooter alive at five seconds and 167 won the round. The replay can explain an exchange even when the window for a warning has passed.

- G2–NAVI Dust2 R20 tick 177588. T5 hit and killed CT4 at +.14 s. T kept the advantage through five seconds. CT won the round.
- Aurora–The MongolZ Inferno R17 tick 169860. At 92.8% the model picked CT2 to hit T4 first. T4 landed the hit at +.14 s. CT2 killed T4 at +.30 s and T5 at +3.11 s.
- Spirit–MOUZ Mirage R32 tick 291630. In a separate AWP study sh1ro was moving and unscoped, took 27 HP from Brollan at +41 ticks and killed him five ticks later. The model gave the kill 47.5% and that reversal 6.4%.

For personal review, start with your own movement, available weapon, last shot and cover. Check whether a teammate could support a second peek from a safe angle. Confirm communications before crediting a sound. In 11,352 helper observations after nonfatal hits, recent fire and weapon details helped forecast another shot within a quarter second. Evidence for hitting back cleanly and surviving was weak. Only 35 of 666 quiet alerts produced clean replies with a second of warning. Keep hidden positions and opposing inventory in spectator review. Neither the demo nor the forecast establishes what a player perceived or which choice would have won.

## Perovskite — the starter can lose the duel

Open `outputs/chimera16/dueldesk_local/perovskite.html` for spectator review. Compare each player's last shot, current weapon and forecast before revealing the first shot, damage, kill, return and round result. Each list takes its first qualifying pause in a round after at least a quarter second without a shot. Lists overlap across 1,285 eligible rounds. Thresholds are exploratory. Median lead runs to the shot on correct calls.

| Call | Hits / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Names starter ≥40% | 210 / 422 | 212 | 51.7 / 49.8% | .34 s |
| Quiet second then starter ≥20% | 54 / 248 | 194 | 25.0 / 21.8% | 2.04 s |
| Quiet second then starter kills ≥10% | 32 / 263 | 231 | 13.9 / 12.2% | 1.77 s |
| Starter is first victim ≥10% | 38 / 313 | 275 | 14.0 / 12.1% | .37 s |
| Starter kills and holds ≥20% | 77 / 278 | 201 | 26.8 / 27.7% | .42 s |
| Starter kills and gets traded ≥2.5% | 10 / 261 | 251 | 4.0 / 3.8% | .37 s |

Of the 54 correctly named quiet starters, 31 took the first kill, seven died first and 40 won the round. In separate three-second replay windows a quiet teammate who resumed shooting first also landed first damage in 412/956 cases, compared with 186/1,026 for the previous shooter. Roles and opportunities differ. Projected openings improved named first-damage Brier from .196451 to .195647 even at fixed event probability.

- MOUZ–Vitality Dust2 R19 tick 147068. CT3 had a 46.5% quiet-start forecast. CT3 fired and hit T3 at +3.38 s and killed T3 at +3.78 s. CT won.
- The same matchup R7 tick 56199. T3 had an 88.5% chance of starting. CT3 actually fired at +.30 s and hit T3 at +.47 s. T3 recovered, killed CT3 at +.61 s and took a second kill at +4.75 s.
- Vitality–Falcons Anubis R17 tick 155187. After 98 ticks since mezii's last shot, apEX dealt first damage 112 ticks later and killed Nucleonz at +123 ticks. Projecting movement raised his first-damage estimate from 20.5% to 26.8%.

**Friendly review.** Without a global silence filter the friendly quiet-start watch produced just 15 hits and 101 misses at 15%, covering 116/3,554 team-rounds. Median correct warning was 1.58 s. A broader question worked better after injuries. Among quiet helpers, 227/393 alerts at 60% correctly anticipated personal gunfire or damage after one quiet second and within eight seconds. Median lead was 2.66 s. Forecasts averaged 63.8% against 57.8% observed. Adding projected friendly cover failed to improve the unsupported-hit score.

Review your own firing lane, last burst and whether a teammate was ready to take over. Check the recording for communications. A demo cue cannot establish perception and the outcomes do not establish whether handing over the angle would have helped. Keep opposing positions and equipment in spectator review.

## Zunyite — distinguish a second shot from effective help

Open `outputs/chimera16/dueldesk_local/zunyite.html` to compare starter and follower forecasts. Reveal the actual shooters, first damage, deaths, trade and winner. The next person must fire within 1.5 seconds of the starter and five seconds of the pause. Lists use the first qualifying call per round among 1,777 rounds. Lead is to the named follower on correct calls. A full second requires no shot, opposing HP loss or death before tick 64.

| Spectator call | Hits / calls | Misses | Forecast / observed | Median lead | Full second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Next shooter ≥40% | 250 / 575 | 325 | 49.8 / 43.5% | .19 s | 4 |
| Follows a quiet start ≥12% | 43 / 394 | 351 | 14.6 / 10.9% | 1.89 s | 43 |
| Joins a teammate ≥15% | 74 / 421 | 347 | 23.3 / 17.6% | .13 s | 3 |
| Kills starter first ≥14% | 75 / 476 | 401 | 19.4 / 15.8% | .19 s | 0 |
| Joins a quiet start ≥3.5% | 2 / 609 | 607 | 4.7 / .3% | 1.70 s | 2 |

- MOUZ–PARIVISION Dust2 R24 tick 212456. CT4 fired at +.02 s. CT2 fired at +.11 s, hit T4 at +.31 s and killed T4 at +.41 s. CT won.
- Falcons–Vitality Inferno R6 tick 56877. The 58.2% call for CT5 to follow CT2 missed. T3 fired next. CT5 still killed T5 at +1.05 s and T3 at +1.41 s.
- IEM Dallas Dust2 R5 tick 28144. Spinx wounded TeSeS. Projected movement raised Jimpphat's follow-up forecast from 37% to 55%. TeSeS killed Spinx 119 ticks later. Jimpphat traded 13 ticks after that. The projected angle opened too early.

The separate common-target study named the right helper on 334/710 spectator calls at 30%. Of those correct calls 251 led to the helper killing the wounded player and 87 met that study's two-second trade definition. Only 26 gave a second before the helper fired. For C4 recovery, 137/186 spectator alerts at 60% hit, with 94 giving at least a second and 1.66 s median lead. FUT–Astralis Mirage R11 tick 86799 had 90% recovery odds. T picked up the bomb at +2.44 s, never planted and lost.

**Friendly review.** Across 3,554 team-rounds, 77/417 calls correctly named someone joining a teammate at 10%. None gave a full second before the first action. For the separate eight-second injury watch, training-only calibration reduced average forecasts from 63.9% to 58.8% on the original 393 alerts, close to 57.8% observed. Reapplying the 60% cutoff gave 98/175 correct. In 34,688 quiet helper observations, separating favorable damage and survival from adverse damage and death improved four-outcome Brier from .47979 to .47866. Extra coordination features did not help.

Review your own movement into the firing lane, whether you could return to cover and when support arrived. Check communications before interpreting a potential step or shot report. Keep hidden positions in spectator review. These predictions cannot establish what players perceived or whether a different timing would have changed the winner.

## Titanite · Follow the C4 through the next fight

Open `outputs/chimera16/dueldesk_local/titanite.html` after rendering. Pick a living T, compare the estimated recovery and plant chances and reveal the result. Each list keeps its first qualifying spectator call per round. Leads measure time to pickup on hits.

| Call | Correct / calls | Misses | Forecast / observed | Median lead |
| --- | ---: | ---: | ---: | ---: |
| Named pickup ≥50% | 139 / 232 | 93 | 67.5 / 59.9% | 1.50 s |
| Pickup after ≥1 s at 35% | 112 / 269 | 157 | 49.9 / 41.6% | 2.18 s |
| Retrieves and survives ≥45% | 140 / 246 | 106 | 63.1 / 56.9% | 1.57 s |
| Retrieves and team plants ≥30% | 65 / 180 | 115 | 42.4 / 36.1% | 1.59 s |

The pickup list covered 232/903 rounds. A different teammate retrieved it 24 times and nobody did within five seconds 69 times. Of 139 hits, 95 gave a full second, 73 led to a plant and 58 ended in T wins. The friendly model alone got 128/218 with 86 full seconds of lead across those hits.

- Spirit–Vitality Mirage R5 tick 34114. T5 killed CT3 at +1.34 s. T2 retrieved the bomb at +4.61 s. T gained a player but never planted and lost.
- Falcons–PARIVISION Mirage R19 tick 178701. The model gave T1 a 73.5% chance of retrieving with a later team plant. T3 retrieved it at +.12 s. The team planted and won.
- MOUZ–Falcons Mirage R9 tick 75501. CT5 killed carrier T2 after 100 ticks. T1 traded 95 ticks later, recovered C4 at +473 ticks and the team planted at +765. The separate contest model named the right CT on 576/823 calls at 50%. Only 127 hits gave both players a second before firing or exchanging gun damage.

**Friendly review.** On quiet pauses the 40% site warning hit 235/394 times with median lead 5.42 s. Only 168 included a second before any CT gunfire, incoming gun damage or death. Recalibration within training improved Brier for that stricter event by .01356 [.00510, .02151]. Check your own movement, who could cover retrieval and which calls were actually shared. Keep unseen positions in spectator review. These observations cannot show that a rotation would have won.

## Cobaltite · Who meets the carrier group?

**Correction, December 22.** The earlier CT-only analysis assigned some possible views to the wrong teammate. Use [Rhodonite](#rhodonite) below for corrected CT forecasts. Treat older results relying on the Petalite ear screen as historical until rerun.

Review `outputs/chimera16/dueldesk_local/cobaltite.html` in spectator mode. At 45%, 787/1,074 first calls were right, with 287 misses and .48 s median lead. The model forecast 69.5% and observed 73.3%. Only 154 hits left both participants clear of gunfire and gun damage for a second.

- Aurora–MongolZ Inferno R17 tick 169720. CT2 hit T2 at +1.58 s and killed T2 at +1.69 s. T planted. CT won.
- MOUZ–Vitality Dust2 R4 tick 29152. The model gave CT4 a 51.3% chance of a contest after a quiet second. No qualifying exchange occurred. T planted and won.

**Friendly review.** At 45%, CT-only calls covered 365/1,777 rounds. Of 214 hits, only 18 offered a full quiet second. A separate quiet-contact watch hit 106/206 with 3.95 s median lead. Review who could turn toward a teammate, cover a withdrawal or return damage. Verify communications before interpreting a possible step. These recordings cannot establish perception or prove that rotating would improve survival.

<a id="rhodonite"></a>

## Rhodonite · When the first hit gets reversed

**Spectator replay.** Monte–paiN Dust2 R2 tick 10663. T2 wounds CT4. CT3 already has a clear estimated line and is aiming within 2.4° of T2. At +16 ticks the model gives CT4 a 64% chance of surviving while T2 dies, against 18% using the resource and firing update. CT3 hits T2 at +23, CT4 returns damage at +40 and CT3 finishes T2 at +50. CT4 survives and CT wins. The demo cannot establish what CT3 heard or whether a call prompted the shot.

At 45% the reversal forecast fired in 553 of 1,716 eligible rounds. It expected 315 successes and got 342, with 211 misses. Only 24 successes gave a second of warning. Use it for explaining the replay. Before damage, the [40% first-pair calls](development/rhodonitecalls.csv) in `outputs/chimera16/dueldesk_local/rhodonite.html` covered 51.6% of rounds. They hit 519/917, with 56.8% predicted and 56.6% observed. Median lead was .19 s. Only ten hits gave a clear first second. A separate delayed call hit 125/1,080 at 1.55 s median lead. In Falcons–MongolZ Mirage R23 tick 171295, a 91% forecast had the right two players but the damage went the other way.

**Friendly review.** Corrected CT contest forecasts at 45% covered 28.3% of rounds and hit 298/503, with 205 misses. They predicted 55.9% and observed 59.2%. Only 12 hits gave a full second before either participant's gun activity. A separate quiet-contact forecast hit 68/331 at 13%. After an injury, the 60% helper-fire alert hit 128/202 with median lead .81 s. Across those 202 alerts, 46 helpers damaged the same opponent and seven of those cases also left the wounded player alive at three seconds. Check your own angle and available cover at the first damage cue. Was the teammate already watching that lane? Check voice communications separately. The spectator identities, positions and survival forecasts stay out of player advice.

## Scorodite · Was someone already covering?

**Spectator review.** Open `outputs/chimera16/dueldesk_local/scorodite.html`. At impact, [named helper kills](development/scoroditedeck.csv) at 12% hit 151/589, with 438 misses and .25 s median lead. Only seven hits gave a second. The separate named trade watch hit 178/1,002. These forecasts describe a fight in progress.

The earlier damage-based model at 20% covered 505/1,784 rounds. It expected 35.4% and observed 211/505 correct, with 294 misses and .125 s median lead. Only two successes left a full quiet second before the helper fired.

- G2–Spirit Nuke R16 tick 128613. CT2 wounded T2. T4 already aimed within 1.26° on an estimated clear line. The model gave T4 55% to answer before T2 died. T4 fired four ticks later, killed CT2 at +36 and T2 survived. T won.
- Legacy–M80 Dust2 R1 tick 4535. T5 had a 48% forecast to answer in time. T1 died at +26. T5 hit at +30, four ticks too late for this prediction.

**Friendly review.** On 10,138 quiet helper opportunities half a second after injury, [forecasting fire then damage](development/scoroditeview.csv) improved reply Brier from .029519 to .029158. Alignment with a possible gun report was more informative than the step estimate. At 15%, direct alerts hit 75/415 with 340 misses and .75 s median lead. Only 14 hits left a second before both firing and damage. Review your angle just before the cue and half a second later. Check whether moving the crosshair left a teammate's lane uncovered. The demo cannot verify hearing, communications or whether the turn improved the round.

## Hemimorphite · Can T reach a plant?

**Spectator replay.** Open `outputs/chimera16/dueldesk_local/hemimorphite.html` and inspect the routes of both teams before revealing the next 20 seconds. At 65% the [combined forecast](development/hemimorphitedeck.csv) covered 369/1,716 eligible rounds. It hit 291 times and missed 78, with 78.2% predicted and 78.9% observed. Median lead on hits was 7.31 s and 215 gave at least five seconds. The 90% list was overconfident, forecasting 93.7% and observing 83.7%.

Two examples from the separate site-access study illustrate how to read the clock.

- NAVI–MongolZ Ancient R6 tick 38863. T3 left CT3 on 26 HP. T4 had the bomb near the site. Projecting site access raised plant odds from 32% to 73%. CT3 and CT4 fell, T planted at +14.08 s and won.
- G2–NAVI Ancient R18 tick 152934. A 92.5% plant forecast missed. T1 eliminated the final CT after .14 s. T won without planting.

**Friendly review.** [Forecasting a quiet second before the next fight](development/hemimorphiteview.csv) improved delayed incoming damage Brier from .078533 to .078215. At 25% the alert hit 145/500, with 355 misses, 28.6% predicted and 29% observed. Median lead among hits was 2.22 s to damage and 1.80 s to personal action. After a teammate takes damage, review your own crosshair, nearby cover and any call you actually received. Estimated sound sectors cannot verify hearing. Keep opponent positions and spectator plant forecasts out of player advice.

## Orpiment · Who can recover the bomb?

**Spectator review.** Open `outputs/chimera16/dueldesk_local/orpiment.html`. The [65% plant alert](development/orpimentdeck.csv) covered 451/1,716 rounds, hitting 361 with 90 misses. It predicted 77.3% and observed 80.0%. Median lead was 8.08 s on hits, with 280 at least five seconds early. At 90% it hit 93/98 but median lead fell to 4.56 s.

In the separate carrier study, compare two Overpass openings. MOUZ–FaZe R1 tick 5195 gave a 75% plant estimate. The carrier died at +3.63 s, a teammate recovered at +5.02 s and T planted at +9.61 s. FURIA–Vitality R1 tick 4485 gave 65%. The carrier died at +10.27 s and recovery took until +31.48 s. No plant followed. CT won both rounds.

**Friendly review.** On 4,633 CT injury clocks, [estimated shot and step bearings](development/orpimentview.csv) improved plant-site Brier from .3360 to .3188. Assigning cues to another teammate scored .3369. At 40%, the site alert hit 387/667 with 280 misses, 39.7% round coverage and 10.5 s median successful lead. Only seven misses involved the opposite site. Review what the team could report, who held each lane and whether a quick return kill changed the need to rotate. Spectator geometry stays private. Demo sound estimates cannot verify hearing or show a rotation would help.

## Anglesite · Reconsidering a site call

**CT review.** When a defender replies, check who is still covering the site. A return kill can reduce immediate pressure even as the next defender becomes exposed. On Vitality–MOUZ Dust2 R2 tick 9625, CT3 got a kill at +1.44 s. The site estimate dropped from 44% to 25% on refresh. Two CTs then fell at +2.42 and +2.80 s. T planted at the called site at +12.20 s.

Of 667 initial [site calls](development/anglesiteview.csv), 19 settled before refresh. Withdrawing below 30% removed 64 misses and 21 hits. The remaining 563 calls hit 356 times, 63.2% observed vs 63.6% predicted with 8.55 s median successful lead. Ten of the 21 lost hits saw the original anchor fall in the next two seconds. A confidence downgrade leaves room to reassess. A site-clear call would overstate the evidence.

**Spectator only.** Open `outputs/chimera16/dueldesk_local/anglesite.html` and pick the next carrier or planter before revealing the outcome. At 50% the [named planter call](development/anglesitedeck.csv) covered 555/1,716 rounds and hit 371, averaging 66.6% predicted and 66.8% observed. Of 184 misses, 50 had another planter. Median successful lead was 8.11 s. At 65% the pickup call hit 37/43 with just 1.67 s median lead. Individual extra-death calls at 50% hit 129/203 with 266 ms lead. Keep these short calls for replay analysis. Player-facing review must omit hidden opponent and C4 information.

## Aragonite · Recheck cover after a return kill

**Friendly review.** [Estimated step reports](development/aragoniteview.csv) near the closest CT accompanied 14.8% two-second loss risk vs 2.8% without. Reversing bearings barely mattered. Check whether a second defender can cover the next exchange. At 30% the nearby anchor alert hit 84/174 with 90 misses and only .68 s median lead. Demo cues cannot establish hearing or causality.

**Spectator only.** On Aurora–MongolZ Inferno R9 tick 99596, T5 had 70% forecast risk of falling first without a trade. CT3 killed T5 1.89 s later. The [50% call](development/aragonitecalls.csv) hit 378/571 across 1,795 rounds, with 193 misses, 59.8% predicted vs 66.2% observed and .266 s median lead. Review after playback. Keep hidden opponents out of player advice.

## Phosgenite · Watch the quiet defender

**Friendly review.** Across 13,814 quiet CT readings, [step directions](development/phosgeniteview.csv) improved one-second firing Brier from .058608 to .057759. Reversed bearings scored .060312. On PARIVISION–Spirit Ancient R3 tick 28920, CT4 turned 91°, fired after .53 s and survived the window. On Spirit–Vitality Nuke R8 tick 66312, CT4 turned 50°, fired after .52 s and died at +1.94 s. Review the angle a teammate could cover while the defender turns. These demo estimates cannot establish hearing or causality. The 40% alert hit 208/327 with 119 misses across 1,639 rounds, 63.9% predicted and 63.6% observed. Median lead was just 188 ms.

**Spectator only.** Open `outputs/chimera16/dueldesk_local/phosgenite.html`. On G2–Vitality Dust2 R17 tick 151383, CT2 killed T2 almost immediately. T1 traded after 1.45 s. The [15% trader call](development/phosgenitedeck.csv) hit 25/80 across 1,795 rounds, with 55 misses, 19.3% predicted vs 31.3% observed and .83 s median lead. Treat it as a replay question. Keep opponent positions and private equipment out of player advice.

## Smithsonite · Spot the opening, then check the outcome

**Spectator replay only.** The [first damage exercise](development/smithsonitedeck.csv) starts with sampled lines blocked twice. At 35% the model named a recipient in 699 of 1,774 rounds. It got 323 right with 376 false alarms, 46.3% predicted versus 46.2% observed. Median lead was 0.48 s on hits and only 65 gave at least a second. Naming both players at 40% produced 165 hits and 216 misses, 49.9% expected versus 43.3% observed. Use the local dueldesk_local/smithsonite.html to pause and reveal. These windows are short for a spoken warning.

- G2 vs Vitality, Anubis R16 tick 134801. The forecast gave CT3 a 75% chance of hitting T4 first. T4 landed damage at +0.31 s. CT3 still killed T4 at +1.39 s and CT won. Review the difference between first damage and finishing a duel.
- [Plant within 12 seconds](development/smithsonitevalue.csv) at parity with sampled lines blocked gave 113 first alerts in 981 rounds at 75%. There were 100 hits and 13 misses, 87.5% predicted versus 88.5% observed. Median lead was 3.77 s, with 31 hits at least five seconds early. PARIVISION vs The MongolZ, Dust2 R17 tick 139692 had a 3v3 with one attacker already close to site. The estimate rose from 58.0% to 85.6% and the plant followed 5.58 s later. Falcons vs FURIA, Mirage R10 tick 81959 rose to 77.5% with no carrier recorded. No plant followed and CT won.

**Player review.** Ask which friendly angle was covered when a teammate fired and whether a safe fallback remained. Use only the player's own recording and known team information for advice. FURIA vs Vitality, Overpass R12 tick 109170 had CT1 fire at +1.16 s and CT3 at +1.75 s. CT3 survived the window and CT lost the round. The [joint fire estimate](development/smithsoniteview.csv) at 20% called 306 of 1,335 rounds with 110 hits and 196 false alarms, 37.1% predicted versus 35.9% observed. Median time to first shot on hits was just 94 ms, to both shots 836 ms. Spectator review found shared enemy contact on only 38 hits. Demo sound and sight estimates cannot establish perception, intent, coordination or causal effects.

## Tantalite · A trade can still leave one side ahead

**Spectator review.** The local dueldesk_local/tantalite.html [loss exercise](development/tantalitedeck.csv) calls one player at 45% in 1,376 of 1,795 rounds. It hit 888 times with 488 false alarms, 64.6% predicted versus 64.5% observed. Median lead on hits was 0.85 s. Only 392 hits gave a second. At 20% for both opponents dying, 242 of 738 hit, 496 missed, 27.6% expected versus 32.8% observed. Median times on hits were 0.45 s to first loss and 1.86 s to both. Only 94 hits matched a first gun kill and trade involving those two.

- Spirit vs The MongolZ, Dust2 R8 tick 60393. CT2 killed T2 at +0.42 s. T4 traded 0.03 s later. CT1 fell at +1.08 s and T won. Aurora vs PARIVISION, Dust2 R10 tick 100953 gave T2 and CT5 a 60% joint call. CT5 died but T5 was traded instead of T2.
- [Recovery alerts](development/tantalitevalue.csv) at 75% hit 141 of 168 across 927 eligible rounds with 27 misses, 83.6% predicted versus 83.9% observed and 0.94 s median lead. FURIA vs The MongolZ, Dust2 R20 tick 184638. Recovery fell from 52% to 3%. Pickup took 13.77 s. No plant followed and CT won.

**Player review.** Check whether a teammate could cover the fallback when the first shot came. Use only friendly information and personal footage. [Fresh reply calls](development/tantaliteview.csv) at 10% hit 65 of 316 in 1,756 rounds, 251 misses, 17.1% predicted versus 20.6% observed. Only 20 hits had shared contact. Median lead was 141 ms to starter fire and 578 ms to reply. Demo reports cannot establish perception, coordination or causation.

## Columbite · Distinguish the exchange from the round

**Spectator review.** The local dueldesk_local/columbite.html [replay](development/columbitedeck.csv) gave the favorite at least five more percentage points in 520 of 1,795 rounds. It won 345 times with 175 misses, 67.6% expected versus 66.3% observed. At 65% for a net player gain within five seconds, 305 of 414 calls hit with 109 misses, 73.6% predicted versus 73.7% observed. Median lead to the first loss on hits was 0.47 s.

G2 vs MOUZ, Vertigo R16 tick 242259. T had an 89.7% forecast of gaining. T2 killed CT5 at +0.72 s. CT1 traded 0.61 s later. Losses stayed equal and T won. MOUZ vs Vitality, Dust2 R6 tick 40137. T probability rose from 80.8% to 85.9%. T3 killed CT4 at +0.48 s but CT won.

**Player review.** When a teammate fired, could you cover the same angle and still reach cover? Check personal footage. [Reply alerts](development/columbiteview.csv) at 50% hit 673 of 910 across 1,786 rounds with 237 misses, 71.4% predicted versus 74.0% observed. Median lead was 203 ms. Aurora vs FURIA, Inferno R16 tick 142816. CT5 fell at +0.156 s and CT2 traded at +0.375 s. On Dust2 R1 tick 4655 in PARIVISION vs The MongolZ, CT4 died at +0.094 s without firing despite 92.3% predicted. Wound timing is spectator-selected. Cues cannot establish hearing, communication or causation.

## Pyrolusite · Who can reply before the next casualty?

**Spectator review.** [Next opponent](development/pyrolusitecue.csv) calls at 35% hit 701 of 1,053 with 352 misses, 67.3% forecast versus 66.6% observed. Median lead was 359 ms. Only 248 hits gave at least half a second.

- MOUZ vs FaZe, Overpass R17 tick 147647. CT3 slowed after killing T1. T4 kept moving and the estimate rose from 19.4% to 70.8%. T4 hit CT3 after 23 ticks and traded after 52. CT won the round.
- NAVI vs PARIVISION, Inferno R17 tick 178845. Four quiet CTs were within 480 route units of the likely site. [T win probability](development/pyrolusitevalue.csv) fell from 77.9% to 70.5%. Three nearby CTs took kills at +1.53, +2.00 and +4.22 s. CT won before a plant. At tick 178949 an 85.6% next-opponent call for T2 missed. CT5 killed T2 24 ticks later. Across 180 first shifts of at least five points the side gaining probability won 109, matching the 60.6% forecast.

**Player review.** Freeze your own footage at a teammate's shot. Can you reach a supporting angle before they lose cover? Check the route back too. [Friendly firing calls](development/pyrolusiteview.csv) at 35% hit 153 of 326, with 173 misses, 48.1% forecast versus 46.9% observed and 0.50 s median lead. In Spirit vs Vitality, Mirage R22 tick 178787, CT4 fell at +.047 s, CT1 traded at +.469 s and CT2 stayed quiet. In FURIA vs Vitality, Inferno R14 tick 128576, T1 had a 78.6% firing estimate but died at +.281 s. T5 fired at +.859 s. These are retrospective prompts. Demo timing and estimated lines cannot establish perception, communication or whether stepping out would improve the result.

## Braunite · A trade can open a second fight

**Spectator review.** The [recovery replay](development/braunitedeck.csv) in dueldesk_local/braunite.html asks which team loses the first player and ends the next five seconds level or ahead in losses. At 25%, 51 of 160 calls hit across 1,795 eligible rounds. There were 109 misses, 28.7% forecast versus 31.9% observed and 219 ms median lead to first death on hits. The separate five-point shifts from quiet players near the likely site hit 91 of 131 with 40 misses, 68.6% forecast versus 69.5% observed.

- FaZe vs NAVI, Nuke R9 tick 61463. CT had a 45.6% recovery call. CT3 fell at +0.48 s, T2 at +0.50 s and T1 at +2.45 s. CT won. MOUZ vs Vitality, Nuke R10 tick 82499. CT had a 44.5% call but lost CT3 at +0.06 s and CT5 at +2.30 s. T won.
- PARIVISION vs Falcons, Mirage R17 tick 161053. CT3 hit T4 at +58 ticks. T4 traded CT4 at +93 and CT3 countertraded T4 at +103. [Other engagement alerts](development/braunitecue.csv) at 40% hit 520 of 713 with 193 misses, 70.1% forecast versus 72.9% observed and 297 ms median lead. Only 163 hits gave at least half a second.

**Player review.** Pause at the friendly shot. From your own screen, could you cover the same approach in time and still get back behind cover? Review the smoke and flash timing. Keep the opposing positions and outcomes hidden until the replay reveal. [Shared sight alerts](development/brauniteview.csv) at 15% hit 75 of 286 in 1,517 eligible rounds, 211 misses, 23.7% expected versus 26.2% observed and 250 ms median lead. In Falcons vs FURIA, Mirage R8 tick 65054, estimated sight for T5 came at +0.25 s, T1 fell at +0.297 s and T5 traded at +0.578 s. In FUT vs Vitality, Mirage R16 tick 124126, CT4 fell at +0.422 s before CT3 gained the line at +0.625 s. Spectator-selected cues cannot establish perception, intent or a safe live prompt.

## Goethite · Review the moment a teammate falls

**Spectator review.** [Surviving trade calls](development/goethitedeck.csv) in dueldesk_local/goethite.html name the teammate who trades within 1.5 seconds and survives another 1.5 seconds or to round end. At 12%, 50 of 232 calls hit across 1,795 rounds, with 182 misses, 16.3% expected versus 21.6% observed and 875 ms median lead to the trade. Five-point shifts for shared coverage hit 92 of 130 with 38 misses, 69.1% expected versus 70.8% observed.

- FURIA vs The MongolZ, Dust2 R9 tick 91836. CT2 killed T1 at +0.06 s. T5 had a 34.6% call and traded 0.22 s later. CT won. NAVI vs Spirit, Dust2 R12 tick 98931. CT5 had a 31.6% call and died at +1.22 s without trading.
- [Other-opponent contact](development/goethitecue.csv) hit 130 of 200 with 70 misses, 69.2% expected versus 65% observed and 530 ms median lead. The MongolZ vs Aurora, Dust2 R5 tick 38724. T2 killed CT4 after 32 ticks. Monte vs paiN, Dust2 R14 tick 135082 produced a 92% miss.

**Player review.** From your own footage, mark the teammate's shot and death separately. At which moment could you first cover the approach? Check the smoke and whether you had room to retreat. [Early sight calls](development/goethiteview.csv) at 15% hit 86 of 292 with 206 misses and 188 ms median lead. PARIVISION vs Vitality, Inferno R24 tick 249887. CT5 gained a line after four ticks, CT4 fell after seven and CT5 traded after 30. FaZe vs MOUZ, Nuke R13 tick 116181. CT2 had a 50% forecast but no sampled sight or shot. These are spectator-selected replays. They do not establish perception or the value of a specific decision.

## Hausmannite · Pause again after a teammate falls

**Spectator review.** The [trade replay](development/hausmannitedeck.csv) in dueldesk_local/hausmannite.html shows how each surviving teammate's trade chance changes. At the 250 ms update, 40% calls hit 245 of 445 across 1,777 eligible rounds, with 200 misses, 54.7% forecast and 55.1% observed. Median lead was 281 ms. Only 63 hits gave at least half a second. At the 500 ms update, 164 of 292 calls hit with 128 misses and 250 ms median lead.

- Falcons vs Vitality, Mirage R16 tick 128030. T2 had killed CT3. CT4's trade chance reached 84.0%. CT4 traded 172 ms later, survived the window and CT won.
- Falcons vs MOUZ, Dust2 R7 tick 59005. CT5 reached 83.9% after T1 killed CT1. No trade came and T won.
- PARIVISION vs Vitality, Inferno R5 tick 48753. CT5 turned from 51° off target to 0.6° and killed T3 half a second later. FURIA vs Vitality, Inferno R5 tick 35368. T4 aligned on CT2 while exposed to three opponents. CT1 hit first and CT2 killed T4 ten ticks later.

**Player review.** Freeze your footage at the friendly death. Check what you could cover then, then advance a quarter second and check whether stepping out opens another angle. [Friendly sight calls](development/hausmanniteview.csv) at 30% hit 84 of 164 with 80 misses and 344 ms median lead. Aurora vs PARIVISION, Dust2 R24 tick 223608. T3 fell after six ticks, T1 gained an estimated line at +32, fired at +45 and traded at +80. MOUZ vs Spirit, Mirage R22 tick 202992 gave 70% but no sampled sight or shot. Demo cues and observer-selected timing cannot establish what was heard or whether a peek would help.

## Ramsdellite · A gun joins the fight

Use the offline spectator deck from ramsdellitedeck16.py. Pause 250 ms after the first sampled reading of the kill. Highlight only living opponents of the killer who have not fired for 750 ms. Ask who in that group shoots first, who damages the killer first and who makes the trade in the next half second. Any shot counts for the first question. Reveal the outcomes separately.

First crossing per list in 1,777 eligible development rounds. Lead is median time to the event on correct calls. No credited ties occurred.

| Call | Calls | Hits | Misses | Expected | Observed | Lead |
|---|---:|---:|---:|---:|---:|---:|
| Shot ≥40% | 661 | 462 | 199 | 64.7% | 69.9% | 203 ms |
| Shot ≥65% | 356 | 300 | 56 | 80.0% | 84.3% | 164 ms |
| Hit ≥25% | 395 | 190 | 205 | 43.3% | 48.1% | 203 ms |
| Trade ≥15% | 293 | 96 | 197 | 24.6% | 32.8% | 266 ms |

Only 86 of the 300 correct high-confidence shot calls gave a quarter second of lead. Use slow replay. Even the correct calls often arrive too late for advice.

- NAVI–Spirit, Ancient R8 tick 52868. CT2 fired, hit and traded 62.5 ms later. The shot forecast was 98%, the trade forecast 63%.
- NAVI–PARIVISION, Inferno R18 tick 184059. CT4 fired after 469 ms but did not hit the killer in the window despite an 80% hit forecast. CT still won.
- Aurora–FURIA, Inferno R4 tick 39438. T4 turned +35.6° following a +30° estimated gunfire direction. Sampled sight came 52 ticks later and fire at +57. MOUZ–Spirit, Nuke R14 tick 131172 shows a similar turn without sight. At a 30% sight threshold only 61 of 136 calls hit, with 250 ms median lead.
- FURIA–Vitality, Inferno R5 tick 35368. T4 faced CT2 with three lines open. CT1 hit first and CT2 killed T4 ten ticks later despite a 71% follow-up kill forecast. The 55% follow-up list hit 81/132 with 68% mean forecast and 280 ms median lead.

For player review, hide spectator names, enemy positions, model probabilities and inferred bearings. Replay the player's own view and available audio. Ask what they could confirm, what their teammate called and whether their next move kept a trade possible. Demo reports, smoke estimates and sampled sight cannot establish what they perceived.

## Maghemite · A different target

Pause the offline spectator deck from maghemitedeck16.py 250 ms after the first reading of a gun kill. Gold highlights the predicted damage dealer and recipient. Only rivals who went 750 ms without firing can start this particular forecast. Anyone can trade. The alternate list calls a hit on someone other than the original killer. Score both names by 1.5 seconds after the original kill.

| First call per list in 1,777 rounds | Calls | Correct | Misses | Expected | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Any pair ≥25% | 825 | 416 | 409 | 48.0% | 50.4% | 375 ms |
| Any pair ≥50% | 434 | 274 | 160 | 63.9% | 63.1% | 297 ms |
| Alternate ≥15% | 501 | 177 | 324 | 34.9% | 35.3% | 375 ms |
| Alternate ≥35% | 240 | 127 | 113 | 50.3% | 52.9% | 328 ms |

The deck credits a predicted pair among tied first contacts. The 50% list includes one credited tie and 166 correct calls with at least 250 ms lead.

- Falcons–FURIA, Mirage R17 tick 145818. CT2 killed T5. T4 hit CT4 after 156 ms as forecast. CT2 went untraded and CT won. A hit on a second defender can be a useful commentary detail even when the trade never arrives.
- PARIVISION–Vitality, Mirage R16 tick 140466. After CT2 killed T5, the forecast gave T4 hitting CT3 a 78% chance. No qualifying damage followed in the window. Avoid narrating a predicted target as a decision already made.
- The separate turn study produced 16 correct late sight-then-shot calls and 132 misses at 8%, median lead 688 ms. In Spirit–The MongolZ Dust2 R8 tick 61058, CT3 turned −54° as predicted without gaining the sampled line or firing.

For player review, hide the spectator panel and use only the player's own view, audio and available calls. Ask which angle their teammate could cover and what information they had before shifting aim. Leave hidden positions and inferred sound directions out of advice.

## Ferberite · Watch the second fight

Pause the offline spectator replay at the 250 ms update. Predict both names in the next opposing gun kill before 1.5 seconds from the original kill. The Other list calls pairs outside the original killer's duel, even though a kill involving that player still defeats the call. Safe additionally requires survival for another 1.5 seconds or until round end.

| First qualifying call per list in 1,777 rounds | Calls | Correct | Misses | Expected | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Any pair ≥25% | 1,023 | 480 | 543 | 44.0% | 46.9% | 344 ms |
| Any pair ≥50% | 418 | 283 | 135 | 62.2% | 67.7% | 250 ms |
| Other ≥25% | 507 | 220 | 287 | 40.9% | 43.4% | 359 ms |
| Safe ≥35% | 706 | 364 | 342 | 47.8% | 51.6% | 266 ms |

Use slow replay. Only 143 correct calls on the 50% list gave at least 250 ms lead. One credited call matched a pair in a tie.

- G2–NAVI, Dust2 R10 tick 86852. T4 killed CT5. Away from that duel, CT3 killed T3 after 281 ms and survived. The two models gave T 24.2% on state and 12.8% including fight risk. CT won.
- Aurora–The MongolZ, Mirage R5 tick 30581. The model gave T4 killing CT2 a 68% chance. CT2 killed T4 after 78 ms. The fight forecast raised T odds from 43.0% to 64.6% and CT won. A confident pair forecast can reverse the direction.
- In the separate screened helper study only 13 of 59 calls hit, 24% forecast and 22% observed with 580 ms median lead. Vitality–Falcons Anubis R14 tick 129539 shows T4 hitting CT2 37 ticks later. PARIVISION–MOUZ Dust2 R14 tick 123786 shows T3 clearing CT5 before T2 could help. That miss does not imply bad support.

For player review, hide the forecast, enemy positions and spectator view. Ask what the player could verify from their own angle, audio and team calls before changing speed or turning. A projected opening along a teammate's line is a replay prompt. It cannot prove the player heard a shot or knew an opponent was there.

## Akaganeite · One forecast per recipient

In the spectator deck, pause 250 ms after the initial kill reading. Pick who will hit a particular player first before 1.5 seconds from the original kill. A shot elsewhere does not cancel that call. For a death call, any opposing gun kill of the named recipient counts. Wounded calls require gun damage without an opposing gun death. The player could still die another way.

| First qualifying call per list in 1,777 rounds | Calls | Correct | Misses | Expected | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Pair ≥45% | 1,027 | 710 | 317 | 65.2% | 69.1% | 203 ms |
| Pair ≥65% | 626 | 509 | 117 | 77.0% | 81.3% | 156 ms |
| Death ≥40% | 860 | 524 | 336 | 55.1% | 60.9% | 344 ms |
| Wounded ≥20% | 887 | 229 | 658 | 24.7% | 25.8% | 313 ms |

On the 65% list, just 174 correct calls gave at least a quarter second of warning. Lead for Wounded is time to first damage. The final classification requires the rest of the window. Review these at reduced speed.

- Aurora–PARIVISION, Dust2 R20 tick 183664. T4 hit CT2 after 109 ms. CT2 died after 344 ms. The gap between those events is the window for reviewing the response.
- Falcons–MOUZ, Dust2 R7 tick 59005. The model gave T1 an 86% chance of gun death. CT5 hit T1 after 94 ms for 46 HP, but T1 avoided a gun death in the window and T won. A correct damage call can still produce an incorrect death prediction.
- In the separate helper race, 36 of 66 help alerts hit against 35% predicted, with 380 ms median lead. On MOUZ–G2 Vertigo R10, T1 cleared CT4 after ten ticks. The forecast put 70% on clearance, correcting an earlier helper false alarm. A quiet ally can remain quiet because the fight has ended.

Keep enemy locations, inferred gunfire sectors and probabilities on the spectator screen. In player review, use the player's own view, audio and calls. Ask what changed between the first hit and the decision to keep fighting or move. Demo cues alone cannot tell us what they noticed.

## Lepidocrocite · Separate the trade from the finish

Pause a quarter second after the initial reading. When the two highlighted players are both at risk, predict whether exactly one will die to enemy gunfire by 1.5 seconds from the opening kill or round end. Then name that player. Check who actually delivered the final shot. In 34 of 336 correct named calls a third player got the kill.

| First qualifying call in 1,777 development rounds | Calls | Correct | Misses | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Exactly one at 60% | 647 | 512 | 135 | 68.2% | 79.1% | 313 ms |
| Exactly one at 75% | 111 | 95 | 16 | 78.8% | 85.6% | 203 ms |
| Name who falls at 45% | 515 | 336 | 179 | 56.0% | 65.2% | 297 ms |
| Original killer falls alone at 35% | 470 | 264 | 206 | 50.3% | 56.2% | 344 ms |
| Adjusted exactly one at 75% | 463 | 380 | 83 | 83.8% | 82.1% | 281 ms |

The adjusted list uses a correction chosen after seeing the misses. Lists overlap and cover different rounds. Of 380 adjusted hits, 221 gave at least a quarter second to the death. The rest of the window is needed to confirm that only one fell. In the 83 misses, both died 18 times and neither died 65 times.

- Spirit–The MongolZ, Dust2 R3 tick 18290. CT4 killed T1. T2 traded CT4 after 219 ms from the pause and T won.
- FURIA–The MongolZ, Dust2 R18 tick 164067. The unadjusted call gave 85% to one gun death. Neither CT5 nor T1 took gun damage during the window. CT won.
- In the separate quiet helper study, 51 of 86 nonlethal hits led to the pair finishing the target before either friendly fell. The helper finished 37 and the original killer 14. At 65%, only 23 of 34 alerts converted against 80.5% forecast. On Mirage 2382614 R23 tick 214340, T1 finished CT5 34 ticks after T2's hit.

Keep opposing locations and forecasts in offline spectator review. For player review, replay the player's own audio, view and calls. Ask whether the turn or retreat started before damage, and which teammate was ready to follow up. The demo cannot establish what anyone heard or why they moved.

## Crocidolite · Who finishes the kill?

Pause a quarter second after the first reading. Name a victim and the opponent who will finish the kill. Other fights can happen first. Check the finisher's survival for another 1.5 seconds or through round end. Each list takes the first qualifying call per round across 1,777 eligible development rounds. Lead measures time to the gun kill.

| Call | Calls | Hits | Misses | Forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|---:|
| Exact kill at 45% | 596 | 382 | 214 | 57.2% | 64.1% | 266 ms |
| Exact kill and survives at 40% | 572 | 326 | 246 | 51.3% | 57.0% | 250 ms |
| Exact kill then falls at 8% | 146 | 11 | 135 | 8.9% | 7.5% | 188 ms |
| Another player hits first at 5% | 94 | 9 | 85 | 6.5% | 9.6% | 500 ms |

Use the last two lists to study misses. In the Fall list, 98 predicted pairs were correct but only 11 finishers died in time. A finisher death can have any cause.

- B8–MIBR, Ancient R12 tick 83077. T1 hit CT3 after 141 ms. T4 finished CT3 at 297 ms and survived the reply. CT still won.
- Falcons–MOUZ, Dust2 R7 tick 59005. CT5 hit T1 at 94 ms for 46 HP. The 87% kill call missed. T won.
- In the separate helper study, 383 of 415 alerts at 85% correctly predicted another shot. Median lead was just 94 ms. On Dust2 2378459 R18 tick 165480, CT5 fired seven ticks later but took 19 ticks to finish T1. A firing window is only one part of a trade.

For player review, rewind before the hit and check movement, weapon and calls from that player's own perspective. Keep inferred enemy movement and positions in spectator review. A change in direction cannot by itself tell us what the player heard or intended.

## Riebeckite · Check the active item before calling a reload

The spectator cards show each living player's item at the pause and changes during the prior quarter second. The item can change again before contact. Review the first qualifying call per list across 1,777 development rounds. Lead is time to the predicted kill on correct calls.

| Call | Correct | Misses | Forecast | Observed | Median lead |
|---|---:|---:|---:|---:|---:|
| Exact kill at 45% | 381/599 | 218 | 58.1% | 63.6% | 281 ms |
| Kill and survive at 40% | 334/590 | 256 | 51.9% | 56.6% | 266 ms |
| Kill then fall at 8% | 12/165 | 153 | 9.1% | 7.3% | 250 ms |
| Different finisher at 5% | 10/117 | 107 | 6.5% | 8.5% | 461 ms |

The last two lists are low-probability review cases. For the survival lists, follow the finisher for another 1.5 seconds or until round end.

- G2–MOUZ, Inferno R20 tick 195557. The player had C4 selected throughout the interval. Zero ammo and no shots provide no evidence of an empty gun. T lost despite the optimistic forecast.
- Dust2 2389984 R11 tick 98946. CT5 fired after three ticks, missed T2 and fell after twelve ticks despite an 88% forecast of interruption.
- Falcons–MOUZ, Dust2 R7 tick 59005. Adding exact items still left an 86% forecast that CT5 would kill T1. CT5 hit T1 for 46 HP, and T1 avoided a gun death during the window.

In player review, check the selected item, actual reload and the player's view and audio before discussing an opportunity to shoot. Keep inferred enemy readiness, location and timing on the spectator screen.

## Arfvedsonite · Did the first shot become a trade?

Open the local dueldesk_local/arfvedsonite.html in BRAUNITE_CACHE for spectator review. Each list takes its first qualifying call per round among 1,777 development rounds. Lists overlap. Lead is the median time to the required event on hits, measured to the kill for Safe and Fall. Survival needs up to another 1.5 seconds to resolve.

| Call | Threshold | Calls | Hits | Misses | Mean forecast | Hit rate | Lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fires within 125 ms | 75% | 1,501 | 1,324 | 177 | 89.3% | 88.2% | 47 ms |
| Fires early and damages named first target | 35% | 754 | 500 | 254 | 59.3% | 66.3% | 125 ms |
| Kills first target and survives | 40% | 483 | 284 | 199 | 49.7% | 58.8% | 250 ms |
| Kills first target then falls | 8% | 51 | 3 | 48 | 8.7% | 5.9% | 281 ms |

The shot calls mostly catch exchanges already in progress. Safe was underconfident on this selection. Fall produced 48 false alarms. Keep these for replay analysis. Only 154 successful Contact calls gave at least a quarter second before both conditions were met.

- Aurora against PARIVISION, Dust2 R20, tick 183664. CT2 killed T2. T4 fired and hit CT2 after 109 ms, finished the trade at 344 ms and survived the reply. T won.
- NAVI against Vitality, Inferno R2, tick 22015. The model gave T3 an 87% chance of firing early and damaging CT2 first. T3 fired after 47 ms and dealt no opposing gun damage. CT won.
- NAVI against Spirit, Ancient R41, tick 328253. CT5 fired, hit and traded T2 after 31 ms and survived the reply. T still won the round.

For player review, use only their own recording and public information. Pause on the weapon change or last shot. Check how long the next shot took, whether a teammate could cover the gap and what happened after the exchange. The spectator model uses hidden state. A demo sound report cannot establish hearing, and these comparisons do not establish which choice would have won.

## Aegirine · Watch the second angle

Open dueldesk_local/aegirine.html in BRAUNITE_CACHE. The spectator cards name a player and an opposing threat. Helper asks which teammate damages that threat before the player takes gun damage. The threat need never shoot. Exposed adds an estimated clear, unflashed line within 45 degrees and weapon readiness within eight ticks. First call per list per round in 1,777 eligible development rounds. Lists overlap.

| List | Cut | Calls | Hits | Misses | Mean estimate | Observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Helper | 55% | 550 | 413 | 137 | 72.6% | 75.1% | 172 ms |
| Exposed | 18% | 207 | 75 | 132 | 40.2% | 36.2% | 156 ms |
| Player hits threat first | 45% | 747 | 471 | 276 | 61.8% | 63.1% | 141 ms |
| Player takes damage first | 65% | 541 | 447 | 94 | 77.4% | 82.6% | 156 ms |

- Spirit against Vitality, Mirage R19 tick 149391. T4 hit CT4 four ticks after the pause. T1 took no gun damage during the window. CT still won.
- MOUZ against Spirit, Mirage R17 tick 158118. An 82% exposed call missed. CT2 took no gun damage and a different CT hit T5 after 938 ms.

Only 159 successful Helper calls gave at least 250 ms of lead. Use these for offline review. From a player's recording check the weapon timer, when a teammate had an angle and whether the two could act together. Spectator probes cannot establish what players saw, heard or intended.

## Augite · Compare the two outcomes before revealing the fight

Open dueldesk_local/augite.html in BRAUNITE_CACHE. Focus selects the player whose possible gun death contributes the most variation to the forecast round odds. The comparison holds the replay at the same pause. Avoiding a gun death includes deaths by other means. Each list keeps its first qualifying call per round among 1,777 development rounds. Lists overlap.

| List | Cut | Calls | Hits | Misses | Forecast | Observed | Median lead to kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Focus player dies to gunfire | 40% | 679 | 398 | 281 | 57.3% | 58.6% | 391 ms |
| Named finisher survives reply | 40% | 701 | 376 | 325 | 54.7% | 53.6% | 266 ms |
| Finisher falls by deadline | 3.5% | 306 | 18 | 288 | 4.7% | 5.9% | 258 ms |
| Finisher falls after deadline | 4% | 391 | 13 | 378 | 5.2% | 3.3% | 328 ms |

- Spirit against The MongolZ, Dust2 R21 tick 176702. CT win estimate 92% if T2 died to gunfire and 70% otherwise. CT4 killed T2 four ticks later. CT won.
- PARIVISION against Vitality, Mirage R16 tick 140041. The model gave T2 an 88% chance of dying to gunfire. T2 lost 34 HP and avoided that death. CT still won.
- NAVI against Vitality, Inferno R12 tick 116732. CT3 killed T1 after 125 ms but fell 1.203 seconds later, just beyond the original deadline. The 80% Safe call missed.

Of the 398 correct Focus calls, 267 preceded the kill by at least 250 ms. The reply lists are useful for studying errors and have too many misses for confident narration. These conditional estimates use spectator information. In player review, inspect the weapon, visible angles and teammate timing available on the player's own recording. The estimates cannot tell us how the round would have ended after a different decision.

## Diopside · Check the order of two events

Open dueldesk_local/diopside.html in BRAUNITE_CACHE. Pause 250 ms after the first kill reading. Check when a teammate first damages the selected threat, then when the player dies, if at all. Stop at the original kill plus 1.5 seconds or round end. First qualifying call per list in 1,777 development rounds. Lists overlap.

| List | Cut | Calls | Hits | Misses | Expected | Observed | Lead to hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Named helper hits | 60% | 555 | 427 | 128 | 75.3% | 76.9% | 188 ms |
| Named helper hits and player survives | 55% | 596 | 436 | 160 | 71.7% | 73.2% | 188 ms |
| Same with exposed player | 25% | 203 | 100 | 103 | 44.9% | 49.3% | 281 ms |
| Hit at or after player death | 9% | 226 | 41 | 185 | 16.6% | 18.1% | 641 ms |

Lead is the median on correct calls. Only 177 correct Helper calls preceded damage by at least 250 ms. Late is an error-review list with a high false alarm rate.

- FURIA against NAVI, Mirage R2 tick 9789. T4 hit CT3 after 156 ms. T3 survived the window. CT won the round.
- Falcons against FURIA, Mirage R13 tick 121162. T4 died after 359 ms. T5 damaged CT4 after 1.094 seconds. Calling that hit a rescue would reverse the order of events.
- Legacy against M80, Dust2 R14 tick 136912. A 44.5% Late forecast missed. T5 hit CT2 after 188 ms and T3 survived.

The spectator odds condition on any teammate hitting the threat. They cannot tell us what a different decision would have achieved. In a player's recording, review when a supporting angle became available and which cues were available before committing.

## Hedenbergite · Review the next shot and the next hit separately

Open dueldesk_local/hedenbergite.html in BRAUNITE_CACHE. Pause 250 ms after the first reading of a kill. Look for a surviving shooter with gunfire and no opposing gun damage in that quarter second. The highlighted opponent is a spectator estimate based on current alignment and estimated clear lines. Stop at the original kill plus 1.5 seconds or round end. Each list keeps its first call per round across 1,777 development rounds. Lists overlap.

| Forecast | Cut | Calls | Correct | False alarms | Expected | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Another shot in 125 ms | 85% | 1,183 | 1,062 | 121 | 92.6% | 89.8% | 31 ms |
| Same, excluding initial killer | 80% | 642 | 553 | 89 | 92.6% | 86.1% | 47 ms |
| Shooter hits opponent first | 45% | 551 | 348 | 203 | 64.3% | 63.2% | 203 ms |
| Teammate hits opponent first | 40% | 326 | 200 | 126 | 58.9% | 61.3% | 266 ms |

Lead measures time to the event on correct calls. One tied hit counted for Support. Just 160 shooter hits and 111 teammate hits gave at least 250 ms of lead. Fast mostly identifies a burst already in progress. Use it to index replay clips.

- FURIA against Vitality, Overpass R16 tick 153281. CT1 fired after 16 ms and hit T1 after 219 ms. T won.
- Falcons against MOUZ, Dust2 R9 tick 67460. CT3 fired after 47 ms. The 86% first-hit call missed because T3 took no gun damage. CT still won.
- Falcons against Vitality, Mirage R4 tick 32660. T5 never fired again in the window. T2 hit CT4 within 47 ms.

For a player review, hide the spectator panel. Check where the crosshair was when the burst started and whether a teammate's supporting angle was available from the player's perspective. Do not infer intent from a shot without damage.

## Enstatite · Review the second angle

Open dueldesk_local/enstatite.html in BRAUNITE_CACHE. Start at the quarter-second pause and stop 1.5 seconds after the original kill or at round end. Review whether each player fired, damaged anyone, and damaged the player who killed them. First qualifying call per list in 1,777 development rounds. Lists overlap.

| Call | Cut | Calls | Correct | False alarms | Expected | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dies without dealing damage | 35% | 687 | 353 | 334 | 51.2% | 51.4% | 250 ms |
| Gun death facing multiple threats | 40% | 121 | 78 | 43 | 62.3% | 64.5% | 477 ms |
| Same, separation at least 30 degrees | 40% | 41 | 34 | 7 | 64.9% | 82.9% | 508 ms |
| Dies after damaging only other opponents | 12% | 224 | 43 | 181 | 19.7% | 19.2% | 641 ms |

Lead is to death on correct calls. The wide list gave 27 correct calls at least 250 ms ahead. Its estimates were low on this small sample. Use the last list for error review.

- NAVI against PARIVISION, Mirage R2 tick 26604. T5 had no shot before falling to CT5 after 375 ms.
- NAVI against Spirit, Mirage R2 tick 14370. An 85.6% wide call missed. T1 hit CT3 after 47 ms and avoided gun death in the window. CT won.
- Falcons against FURIA, Mirage R11 tick 87215. T1 hit CT2 after 188 ms and fell to CT5 after 672 ms. CT won.

For player review, hide the spectator overlay. Before the first shot, identify the lanes visible from that player's camera and whether cover was within reach. Check available audio separately. Avoid attributing knowledge of a second opponent from the replay model.

## Jadeite · Freeze the replay before the opening

Open dueldesk_local/jadeite.html in BRAUNITE_CACHE. Check the opponent's estimated line at 125, 250 and 375 ms. First call per list in 1,761 development rounds. Lists overlap.

| Call | Cut | Calls | Correct | False alarms | Expected | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Closed to any open sample | 50% | 486 | 342 | 144 | 69.2% | 70.4% | 125 ms |
| Open through all samples | 50% | 298 | 181 | 117 | 56.1% | 60.7% | 375 ms |
| Opening and gun damage | 30% | 302 | 151 | 151 | 43.1% | 50.0% | 500 ms |
| Multiple threats, sampled line and damage | 40% | 83 | 49 | 34 | 53.4% | 59.0% | 328 ms |

Lead on correct calls runs to the first open sample, last required sample for Hold, or damage for the last two lists. A hit can precede the sampled line. Gaps between samples are unknown.

- Falcons against FURIA, Mirage R6 tick 49622. CT2 had a line to T4 at all three samples and dealt damage after 406 ms.
- Falcons against MOUZ, Dust2 R3 tick 13951. T5 had two open samples against CT5 but dealt no damage. The 69.9% joint call missed.

For player review, hide the spectator panel and check whether the weapon was ready before the visible opening closed. Compare the player's actual stopping point to the projected path before commenting on movement.

## Omphacite · Watch the 250 ms sample before judging the shot

Open dueldesk_local/omphacite.html in BRAUNITE_CACHE. Read the target first and then the opponent. The first qualifying call in each of 1,761 development rounds is eligible per list. Lists overlap.

| Spectator call | Cut | Calls | Correct | False alarms | Expected | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moving to slow with open line | 35% | 130 | 54 | 76 | 40.3% | 41.5% | 250 ms |
| Same with later damage | 20% | 172 | 57 | 115 | 26.1% | 33.1% | 328 ms |
| Early fire, slow open line, later damage | 25% | 187 | 70 | 117 | 31.5% | 37.4% | 344 ms |
| Projected opening, slow open line, later damage | 10% | 128 | 21 | 107 | 15.6% | 16.4% | 469 ms |

Lead runs to the sample or to later damage on correct calls. Early fire may target somebody else. The last two lists allow an initially slow shooter.

- NAVI against PARIVISION, Inferno R5 tick 50678. T3 fired, was slow with a line at 250 ms and damaged CT4 at 719 ms. CT won.
- B8 against MIBR, Ancient R3 tick 19253. T5 damaged CT2 at 359 ms, yet the 50.3% conversion call missed because T5 was still moving at the sample.

Separate quiet contact review covered 622 rounds. At 60%, the quick shot call hit 304/438, with 134 false alarms and 125 ms median lead. At 35%, teammate support hit 55/104 with 49 false alarms and 188 ms median lead.

For player review use only the player's own footage. Mark the first visible contact, movement change and first shot separately. Check when a teammate actually had a chance to join from their own viewpoint. Avoid inferring the player heard a cue or that stopping would have won the fight.

## Kosmochlor · Call the trade before either kill

Open dueldesk_local/kosmochlor.html in BRAUNITE_CACHE. Each list takes its first qualifying forecast per round across 1,777 development rounds. Reply names the player who will fall. Exact also names both shooters. Covered and Elsewhere split exact predictions by whether the named responder has an estimated ready line now. Lists overlap.

| Call | Cut | Calls | Correct | False alarms | Expected | Observed | Median lead to reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reply | 10.5% | 237 | 45 | 192 | 14.9% | 19.0% | 1.063 s |
| Exact | 7% | 299 | 39 | 260 | 11.0% | 13.0% | 1.047 s |
| Covered | 4.5% | 161 | 17 | 144 | 8.9% | 10.6% | 906 ms |
| Elsewhere | 6% | 303 | 37 | 266 | 9.7% | 12.2% | 1.188 s |

- Aurora against FURIA, Inferno R2 tick 23105. T1 killed CT3 at +766 ms. CT2 answered at +1.406 seconds. The call assigned 24.4% to the full sequence.
- FURIA against The MongolZ, Dust2 R4 tick 43849. A 33.4% exact call failed at the first step. CT1 survived the gun death window.

Use these low-probability calls to select spectator clips. After a death, a separate screen and gaze model at a 50% cut called 102 of 1,547 rounds, with 61 hits, 41 misses, 60.5% expected and 375 ms median lead. The reading missed 36 faster trades.

For player review, watch the two friendly perspectives separately. Mark the first visible contact, weapon readiness, the teammate's death and the next shot. Check whether the teammate could fire before calling a missed opportunity. Avoid inferring a voice call from aligned cameras.

## Esseneite · Reassess after the trade

In 783 rounds with eligible trades, the first survived wound within 250 ms of the trade flagged 35 rounds. There were 31 counters, four false alarms and 297 ms median lead on hits. Coverage was just 4.5%. Avoid generalizing that hit rate to all trades.

Open dueldesk_local/esseneite.html in BRAUNITE_CACHE for a separate spectator study starting at the kill tick. Each list retains one first qualifying call per round among 1,140 rounds.

| Trade forecast | Calls | Correct | False alarms | Expected | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Surviving opponent already hit killer | 46 | 25 | 21 | 44.3% | 54.3% | 188 ms |
| At least 30% | 76 | 38 | 38 | 43.5% | 50.0% | 477 ms |
| At least 50% | 19 | 9 | 10 | 62.7% | 47.4% | 156 ms |

- Falcons against PARIVISION, Mirage R17 tick 161146. T4 killed CT4 and fell 156 ms later to an opponent who had already hit T4.
- Aurora against The MongolZ, Inferno R1 tick 8318. CT5 killed T5 and avoided the predicted gun trade despite a 67.5% forecast.

For player review start with the kill feed, personal damage feedback and visible cover. Check the timing of the next shot and movement. Keep attacker identity and unseen lines in spectator analysis.

## Petedunnite | Pause on the first hit after a trade

Look for a player who avenged a teammate within 1.5 seconds and took gun damage in the next 250 ms while surviving that damage tick. Freeze the replay there. Did they keep shooting, move to cover or have a teammate ready to take the next fight?

Across 783 eligible development rounds, 35 triggered this review once. The trader fell to gunfire within 1.5 seconds of the trade in 31 cases. Four were false alarms. In 27 of the 31, the player who landed the first hit also finished the trader. That last detail belongs to spectator review.

| Delay from hit | Reviews still possible | Counters captured | At least 250 ms left before counter |
|---|---:|---:|---:|
| None | 35 | 31 | 21 |
| 62.5 ms | 35 | 31 | 14 |
| 125 ms | 29 | 25 | 12 |
| 250 ms | 25 | 21 | 10 |

- MOUZ against Vitality, Dust2 R12 tick 102417. T5 fell six ticks later, just 94 ms. Rewind to the approach to review the choice of angle.
- Falcons against Vitality, Inferno R3 tick 27788. CT3 took the hit but avoided a gun counter through the deadline. Compare the exit route and friendly support before drawing conclusions.

Use this to find replay moments. Even at the hit, median lead among counters was only 297 ms. Nothing here establishes that the player saw the threat or could have escaped.

## Johannsenite | Who can punish the follow-up shot?

For spectator review, freeze the first miss within 250 ms after a kill. The model picks one opposing player who might kill the shooter in the next second. Take the first qualifying alert in each of 1,759 development rounds.

| Threshold | Alerts | Correct killer | False alarms | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| 35% | 352 | 172 | 180 | 50.5% | 48.9% | 250 ms |
| 50% | 167 | 108 | 59 | 62.9% | 64.7% | 188 ms |
| 65% | 62 | 46 | 16 | 74.4% | 74.2% | 125 ms |

At 35%, 19 false alarms involved a different killer. Only 89 correct calls had at least 250 ms of lead. Use these as replay bookmarks.

- Falcons against Vitality, Mirage R16 tick 147079. The model assigned 90% to CT4 killing T1. It happened four ticks later.
- Falcons against The MongolZ, Mirage R11 tick 77923. The model assigned 77% to CT1 killing T2. T2 survived the next second.

For player review, rewind before the shot. Check the player's own view, personal damage, available cover and friendly positioning. Did a teammate have time to help before the next hit? In a separate teammate review, a 50% alert found 37 later hits in 64 calls with 203 ms median lead. A demo cannot establish what was seen, heard or communicated.

## Schefferite | Does the next angle open in time?

In spectator review, pause at the first miss within 250 ms after a kill. Compare the current line with where both players would be in 250 and 500 ms if they kept moving. Scrub forward to check whether either stopped, turned or changed elevation. Keep smoke and flash reports visible as separate cues. A line through estimated smoke can still end in a kill.

The GPU model below uses the current pose, smoke and flash layers. The movement projection was tested separately. Count the first alert in each of 1,759 eligible rounds. Success requires the named opponent to kill the shooter in the next second.

| Threshold | Calls | Hits | False alarms | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| 35% | 395 | 219 | 176 | 53.5% | 55.4% | 266 ms |
| 50% | 226 | 149 | 77 | 64.4% | 65.9% | 250 ms |
| 65% | 94 | 69 | 25 | 75.0% | 73.4% | 156 ms |

At 35%, 120 correct calls left at least 250 ms. Among 42 calls with an estimated smoke intersection, 21 hit. Only eight of those left 250 ms.

- PARIVISION against Spirit, Ancient R18 tick 178054. CT3 had an estimated smoke intersection toward T2. The forecast was 81.5% and CT3 killed T2 62 ticks later. The ray was measured at the miss. It cannot establish a kill through smoke.
- MOUZ against Vitality, Dust2 R17 tick 147542. T5 had a similar obstruction and a 62.4% forecast against CT2. CT2 survived the next second.
- Legacy against M80, Dust2 R1 tick 4535. T5 damaged the attacker 30 ticks after T1 was wounded, four ticks after T1 died. Review that as a follow-up, without assuming it could have saved T1.

For the player's own review, use their visible cover, movement and friendly cues. Ask where they could stop or move while a teammate catches up. Leave hidden opponents and inferred sightlines in the spectator replay.

## Bustamite | Reviewing danger away from the shooter

Freeze at a miss. For spectator review, look for a projected new incoming camera line within half a second and a one-second death forecast of at least 35%, at least 15 percentage points above the static model. Keep the first alert per role per round, choosing the highest probability on ties.

| Player at risk | Calls in 1,794 rounds | Deaths | False alarms | Forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Shooter | 418 | 222 | 196 | 51.5% | 53.1% | 406 ms |
| Another teammate | 175 | 88 | 87 | 47.8% | 50.3% | 367 ms |
| Opponent | 457 | 259 | 198 | 49.1% | 56.7% | 406 ms |

- MOUZ against Spirit, Mirage R39 tick 349224. T4 missed. T1's risk rose from 59% to 86%. T1 died one tick later. Rewind to see how both players entered their fights.
- Falcons against FURIA, Mirage R24 tick 197820. CT1 missed. CT5's risk rose from 43% to 69%, but CT5 survived the next second.

Only 65 of the 88 correct teammate calls gave at least 250 ms of lead. Use these moments to review positioning. From the player's view, check whether a teammate was covering the crossing and whether a visible exit stayed open. Keep unseen opponents, predicted lines and probabilities in spectator analysis. The miss marks the replay time and does not establish why someone else died.

## Wollastonite | Two points to pause a trade

**Before the kill**, pause on a miss. The model can name a potential trader before it knows who will die. At the first 20% alert per round, 106 of 352 calls across 1,794 rounds named the right player. Another 36 had a trade by a different teammate. Median lead among correct calls was 164 ms to the initial kill and 602 ms to the trade. This is a low-precision replay filter.

- FaZe against MOUZ, Nuke R7 tick 53404. T3 missed. The model gave T1 a 38% chance of trading the next kill. CT1 killed T3 after 22 ticks and T1 killed CT1 another 41 ticks later.
- Legacy against M80, Dust2 R5 tick 35793. T5 missed. The model gave T4 a 44% chance. CT2 killed T5 after 23 ticks and no trade followed within the deadline.

**At the kill**, use the kill feed to select the forecast for the observed pair from the latest preceding miss. Across 6,645 distinct eligible kills, 820 were traded. On the 5,392 kills with more than one prior reading, the newer forecast improved trade Brier from .09302 to .08239.

| First named alert across 1,735 rounds | Calls | Right player | False alarms | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| 30% | 429 | 214 | 215 | 44.8% | 49.9% | 375 ms |
| 40% | 280 | 162 | 118 | 51.8% | 57.9% | 344 ms |
| 50% | 140 | 91 | 49 | 60.5% | 65.0% | 297 ms |

The two review points have different eligibility and timing. At the 40% kill alert, 102 correct calls left at least 250 ms. For player review, rewind to the teammate's own view. Was the weapon ready, was the crossing visible, and how long did it take to reach the angle? Use hidden geometry and forecasts only in spectator analysis.

## Pectolite | Read the window before the shot

**Spectator review.** Pause MOUZ–The MongolZ, Ancient round 7 at tick 46,146. After T5 missed, the model gave T5 a 92% chance of being the first casualty within a second. T5 died 22 ticks later. Compare Falcons–Natus Vincere, Inferno round 18 at tick 172,743. The model put 90% on CT4, yet T3 died first 18 ticks later. On Spirit–Vitality, Mirage round 9 at tick 61,463, T2 drew 86% and nobody died in the next second. These are selected high-confidence examples.

| First named warning in 1,794 eligible rounds | Calls | Correct | False alarms | Mean forecast | Observed | Median lead on hits | Hits with ≥250 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50% | 1,672 | 1,064 | 608 | 64.8% | 63.6% | 250 ms | 539 |
| 65% | 1,438 | 1,065 | 373 | 73.8% | 74.1% | 203 ms | 446 |
| 80% | 633 | 556 | 77 | 83.6% | 87.8% | 141 ms | 139 |

A higher threshold changes the moment and sometimes the named player. At 50%, 329 false calls involved somebody else dying first. Without the weapon features, 540 correct calls left at least 250 ms. Better average prediction did little for early warnings.

**Trade review.** B8–MIBR on Ancient, round 15, tick 116,920. T5 gained an estimated line eight ticks later and traded at +24. The team lost the round. At the 15% threshold this line forecast hit 111 of 346 calls across 1,245 eligible rounds, with 235 misses and 375 ms median lead. Separately, a 30% alert for help arriving before either duelist died hit 84 of 197 calls. In the other 113, the victim died first 53 times, the attacker died first 30 times and 30 remained unresolved.

**Player review.** Rewind to your own view before the miss. Was your weapon still recovering when you crossed? What could you see or hear then? Could a teammate cover the crossing before your next shot? Check the replay before drawing conclusions. Demo events cannot establish what you noticed, and the model cannot tell whether waiting would have won the round.

## Serandite | Did anyone trade the kill?

At the first 30% alert per round for losses on both sides within two seconds, 314 of 636 calls were correct across 1,794 eligible rounds. There were 322 false alarms. The mean forecast was 35.9% against 49.4% observed. Only 183 calls included a teammate killing the first victim's killer. Median lead was 211 ms to the first casualty on correct calls and 984 ms to the reply on trades.

**Spectator replay on Dust2**

* The MongolZ–Vitality, round 16, tick 141,053. T4 killed CT1 four ticks later. CT4 killed T4 at +17. This was a trade.
* Legacy–M80, round 1, tick 4,471. T4 killed CT1 at +26. T1 died at +90. T4 survived the window.
* G2–Natus Vincere, round 4, tick 34,155. The forecast was 57%. Only T players died.

The separate trade model at 20% hit 169 of 581 calls, with 412 false alarms. Use these forecasts to select replay clips. For player review, switch to your own view. After the first shot, how long did you have a clear angle? Was your crosshair at the right height when you stopped? Demo sound and sight estimates cannot establish what you perceived or whether another choice would have won.

## Roselite | Finding a trade worth reviewing

**Spectator review.** In 1,794 rounds, take only the first eligible miss in each round. Rank those clips by the probability of the most likely trader. Among the top 100 clips, a trade occurred in 34 and the model identified the right player in 28. The direct model found 10 correct names in its own top 100. The linked model gained 18 percentage points [9, 27] at fixed rankings. It still produced 72 false calls. This is an offline clip queue.

For a running replay, take the first crossing per round. Lead times below use correct named calls only.

| Named threshold | Calls | Correct | False | Mean forecast | Observed | Lead to death | Lead to trade |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | 1,131 | 220 | 911 | 15.2% | 19.5% | 203 ms | 891 ms |
| 20% | 425 | 128 | 297 | 24.5% | 30.1% | 172 ms | 641 ms |
| 30% | 99 | 40 | 59 | 33.4% | 40.4% | 125 ms | 500 ms |

At 20%, just 43 correct calls preceded the first death by at least 250 ms. The identity forecast is more useful for selecting a replay than issuing live advice.

* FaZe–MOUZ, Nuke round 7, tick 53,404. T3 missed. CT1 killed T3 at +22 ticks and T1 traded at +63, as forecast. T lost the round.
* Falcons–MOUZ, Dust2 round 18, tick 159,547. The forecast favored T1. T3 killed CT3 and CT1 traded instead. The model had the wrong side of the opening duel.
* Legacy–M80, Dust2 round 5, tick 35,793. The forecast put 47% on T4. CT2 killed T5 at +23 with no reply inside the window.

**Player review.** Start from your own view a second before the teammate falls. What did you actually see or hear? When was your weapon ready? Watch the gap between your teammate's crossing and your own. After a return kill, check how long you remained exposed. Use only the information available in that view.

## Linarite | Can the trader survive the next fight?

**Spectator forecast.** Before the opening death, name a player who will trade within two seconds and survive for two seconds after the reply or through round end. At most one alert per eligible round, across 1,794 rounds.

| Threshold | Calls | Correct | False | Mean forecast | Observed | Median lead to opening | Median lead to trade |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | 1,020 | 178 | 842 | 14.5% | 17.5% | 203 ms | 828 ms |
| 15% | 605 | 145 | 460 | 19.2% | 24.0% | 172 ms | 641 ms |
| 20% | 302 | 86 | 216 | 24.1% | 28.5% | 125 ms | 609 ms |

Lead times cover correct calls. Only 46 of the 145 correct 15% calls came at least 250 ms before the opening death. Use these to find clips. The high false alarm rate makes them poor live instructions.

* FaZe–MOUZ, Nuke round 7, tick 53,404. T3 fell at +22 ticks. T1 traded at +63 and survived the follow-up window. T still lost.
* NAVI–Spirit, Dust2 round 22, tick 203,574. T4 fell at +23 ticks. T3 traded at +43 but died at +87. The name was right and the survival call was wrong.
* Legacy–M80, Dust2 round 5, tick 35,793. The forecast gave T4 44%. T5 died at +23 and T4 at +49 without a reply.

**Player review.** After the return kill, pause on your own screen. What angle are you still holding? What new information did you get from sound or teammates? Replay the next half second and check if you switched targets or kept firing down the same line. In the development sample, fresh positions at that point helped predict danger more than extra burst counts. A demo cannot establish what you heard or whether switching would have saved you.

## Erythrite | When the round becomes a 1v1

**Spectator review.** Starting with at least three players alive, predict a 1v1 roster at the two-second deadline or round end. This counts players. A round can finish with one survivor on each side. At the 35% threshold, 27 of 28 correct clips were still active two seconds later.

| First crossing in 1,794 rounds | Calls | Correct | False alarms | Mean forecast | Observed | Median lead to last required death |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 188 | 34 | 154 | 19.1% | 18.1% | 648 ms |
| 20% | 113 | 37 | 76 | 32.6% | 32.7% | 484 ms |
| 35% | 60 | 28 | 32 | 49.7% | 46.7% | 203 ms |

Higher thresholds can shift the first call to a later miss. At 35%, only five correct calls left at least half a second. These are replay bookmarks.

* MOUZ–Spirit, Mirage round 6, tick 42,645. T5 missed in a 2v1. A T player fell 38 ticks later, leaving a 1v1 as forecast. T still won the round.
* G2–Vitality, Dust2 round 17, tick 151,845. CT1 missed in a 1v2. The model gave a 65% chance of a 1v1. CT1 died 31 ticks later and the round ended.
* For a different question, forecasting exactly one death on each side at 20% produced 311 hits and 662 false alarms. Correct clips had 938 ms median lead to the second death. Check the kill feed before calling it a trade.

**Player review.** In a 2v1, pause on your own view before committing. Could you cover your teammate's next contact from there? When your teammate moves, check how much of the crossing you can actually see. A spectator's projected line through the next second is unavailable to the player.

## Adamite | Was the rival already firing?

**Spectator replay only.** Start with a missed shot. Find the rival nearest the shooter's crosshair and check whether that rival fired in the previous half second. If they were quiet, freeze the replay and inspect their alignment to every possible target. A line to someone else can explain the next shot. The forecast counts gunfire in any direction.

At the first 50% crossing in each of 1,792 eligible rounds, the model called 950 clips. It got 559 right with 391 false alarms. Mean forecast was 59.7% against 58.8% observed. Median lead on hits was 62.5 ms. Use this to find clips for review.

* MOUZ–Vitality, Nuke round 1, tick 2,958. T1 missed. CT1 fired two ticks later. The forecast was 62%. The gap is too short to claim the miss triggered the shot.
* Same match, round 9, tick 71,669. T4 missed. CT3 had a 58% forecast but stayed quiet through the next eight ticks. An apparent opening does not guarantee a shot.

**Player review.** Pause on your own missed shot. Check your ammo and whether a teammate was already firing before you peeked. Replay from their view to see whether you could both cover the same angle before the first player took damage. Avoid crediting a coordinated reply based on overlapping gun sounds alone.

## Mimetite | Who can still reach the site?

**Spectator replay.** Freeze at the missed shot. Compare the round estimate for zero casualties with the average across possible casualty counts over the next two seconds. Both estimates use the current rosters, weapon and geometry forecasts, round clock and access to the two bombsites. This difference describes the model's expectations. It cannot tell us what would have happened if the shooter held back.

First crossing in either direction scored separately across 1,794 eligible rounds. A hit requires the predicted side to lose fewer players over the next two seconds. A tie counts as a miss. Lead runs to the first casualty on hits.

| Change in shooter's win estimate | Calls | Hits | Misses | Mean chance of a favorable margin for the indicated side | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Up 15 points | 511 | 346 | 165 | 67.2% | 67.7% | 297 ms |
| Down 15 points | 652 | 426 | 226 | 67.3% | 65.3% | 203 ms |

* MOUZ–Vitality, Nuke round 1, tick 2,901. After CT1 missed, the CT estimate rose from the 31% no-casualty scenario to 47% across outcomes. Three Ts and no CTs fell within two seconds. CT won. The model still had CT as the underdog at the pause.
* Same match, round 5, tick 32,216. After T5 missed, the estimate for T moved from 26% to 46%. Two Ts and one CT fell. T lost the round. A projected advantage in the exchange can disappear immediately.
* At the separate 40% threshold for a previously quiet rival to hit the shooter within 250 ms, projected lines gave 312 hits and 374 false alarms in 1,792 eligible rounds. Mean forecast was 45.9%, observed 45.5%, median lead 109 ms. Use these as bookmarks for slow replay.

**Player review.** Using your own view and teammate information, trace the route to the objective if your teammate falls. Could you still reach it in time? When reviewing a trade, check whether you covered the same angle while your teammate was alive and whether a second route remained open. The observer's rival aim, weapon timers and hidden positions stay out of the advice.

## Pyromorphite | Can someone trade the C4 carrier?

**Observer replay only.** Freeze on the first missed shot each round where the current carrier's estimated chance of dying within two seconds crosses the threshold. The forecast tracks that player even if the bomb changes hands. It cannot establish a bomb drop.

| Threshold | Calls in 1,750 eligible rounds | Deaths | False alarms | Mean forecast | Observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40% | 896 | 510 | 386 | 57.0% | 56.9% | 391 ms |
| 50% | 760 | 502 | 258 | 65.2% | 66.1% | 344 ms |
| 75% | 379 | 334 | 45 | 81.8% | 88.1% | 266 ms |

At 50%, 184 correct calls gave at least half a second of lead. The carrier was the first attributed victim in 427 hits. A teammate then killed the attacker within the original two seconds in 71 of those clips. Many calls are too late to act on.

* MOUZ–Vitality, Nuke round 2, tick 5,604. T2 had C4 and missed. T2 fell four ticks later. T5 traded at +89 ticks and T still lost.
* Same match, round 18, tick 158,033. CT5 missed. Carrier T1 fell at +7 ticks, T5 traded at +95 ticks and T won. Review what access remained after the reply in both rounds.
* Round 8, tick 64,043. The forecast gave carrier T1 a 59% risk. T1 died 199 ticks later, outside the two-second window. This counts as a false alarm.

**Player review.** Before a teammate carrying C4 commits, check whether you could reach their position from cover. If you are carrying, review where the bomb would land if you lost the duel. On replay, separate the teammate who can return fire from the one who can recover the bomb.

## Vanadinite | Who could have traded the carrier?

**Observer replay.** Freeze on a miss with a known living C4 carrier. Follow the first attributed opposing kill and any teammate who kills that attacker strictly later within the original two seconds. The model forecasts all possible players before the kill. This is about the player holding C4 at the pause. The bomb can change hands.

| First call per round, 1,750 eligible | Calls | Correct | False alarms | Mean forecast | Observed | Median lead to carrier death on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carrier falls first without a trade, 50% threshold | 557 | 341 | 216 | 63.0% | 61.2% | 297 ms |
| Carrier falls first and the named teammate trades, 15% threshold | 153 | 40 | 113 | 19.4% | 26.1% | 164 ms |

The second call got the carrier as first victim 97 times. Only 48 of those led to trades and the model identified 40 of the responders. Even on correct calls, none left half a second before the carrier died. Median time until the trade itself was 688 ms. Use these clips to review spacing.

* MOUZ–Vitality, Nuke round 2, tick 5,604. T2 missed with the bomb. The model gave T5 a 19% chance to trade T2. T2 died four ticks later and T5 traded at +89. The Ts lost.
* Falcons–Vitality, Inferno round 18, tick 162,645. Carrier T3 missed, died seven ticks later and T2 traded at +81. The model gave that sequence 21%. The Ts won.
* MOUZ–Vitality, Nuke round 10, tick 82,486. The model gave T3 a 16% chance of trading carrier T1. CT3 died first instead. A likely responder only matters if the opening actually unfolds.

**Player review.** From your own view, mark where you first had a shot at the angle your teammate was clearing. Were you ready to fire then? Compare the time it took to get a second angle with the time your teammate stayed exposed. After a trade, check who could continue toward the objective.

## Wulfenite | Replay markers for plant completion

First crossing of .75 per eligible round. Five seconds flags 204/1,793, with 173 completions, 31 false alarms, 82.4% expected versus 84.8% observed. Median successful lead is 2.47 s, only 45 exceed three seconds. Ten seconds flags 330, with 287 hits and 43 false alarms, 82.1% expected versus 87.0% observed and 3.91 s median lead.

Spectator review only. MOUZ–Vitality Nuke round 9 tick 72908 scores 87% and the plant completes 2.95 s later. FURIA–Vitality Overpass round 11 tick 101739 scores 86% with no completion. Review who could cover the carrier during the stop. Player review should use the player’s own view and available cues. Neither marker proves a player heard a cue or that stopping caused a win.

## Stolzite | How early is the carrier warning?

For offline spectator review, use the first 50% crossing per eligible round. The explicit carrier model flags 750 of 1,750 rounds with 498 hits and 252 false alarms. Mean forecast 65.1%, observed 66.4%. Median lead to death is 328 ms. Only 178 of 750 warnings precede a qualifying death by at least half a second. This is usually too late for advice.

Restricting the missed shot to another T gives 168 alerts in 1,634 eligible rounds. There were 108 hits, 60 false alarms and 35 hits with at least half a second of lead. The teammate need not be escorting the holder. In FURIA–Vitality Inferno R12 tick 102528, T4 misses and T2 dies 1.61 s later. Compare MOUZ–Vitality Dust2 R1 tick 4725, where the 72% warning misses the window because T1 lives another 2.22 s.

In Aurora–FURIA Inferno R15 tick 133203, CT4 hits T3 and kills T5 three ticks later. Review the overlap from the spectator view. The direct other-target marker at 25% gives 53 hits and 62 false alarms with 47 ms median lead. In player review, freeze before contact and check whether the player could see a teammate crossing their own firing line. Keep enemy positions, inferred hearing and future outcomes out of player advice.

## Carminite | Review the opponent's other options

When the shared-exposure model first drops a player's one-second injury estimate by at least ten percentage points, 102 of 405 flagged players take damage. Mean predicted risk moves from 39.0% to 26.1% against 25.2% observed. These readings were selected by prediction change. They do not establish that a teammate deliberately distracted an opponent.

At each miss, select the highest-risk other teammate who has taken no opposing gun damage for half a second. The first 50% crossing flags 709 of 1,794 rounds, with 469 hits and 240 false alarms. Expected 61.2%, observed 66.1%. Median lead is 219 ms, with 218 hits at least 250 ms early. In MOUZ–Vitality Nuke R9 tick 72017, T1 misses and T3 takes damage 33 ticks later. In R2 tick 9367, T5 takes damage after 149 ticks, outside the forecast.

Spectator replay example. In MOUZ–Vitality Mirage R19 tick 149099, CT5 kills T5 and damages T2 eight ticks later. At 20%, double-hit markers produce 22 hits and 47 false calls with 78 ms median lead. For player review, rewind to the approach and check whether the player could see a teammate crossing the same lane. Review lateral spacing and whether both players could still cover each other. Do not present an unseen opponent's aim or inferred hearing as known.

## Fornacite | Check whether both teammates can still shoot

NAVI–Spirit Mirage R21 tick 189068. T3 and T5 spread while covering CT2. T5 deals 34 damage 14 ticks later and T3 finishes two ticks after that. In player review, use the player's own view to check when the teammate clears the firing lane and whether the angle remains available. A single replay cannot establish that spreading caused the kill.

At an 80% threshold, the post-kill spectator model flags a shooter-side win in 472 of 1,006 rounds. It gets 428 right with 44 false alarms, mean forecast 91.5% versus 90.7% observed and 14.86 seconds median remaining.

For delayed injury, take the highest forecast across live players at the first 25% crossing. Of 1,488 flagged rounds, 454 hit the target window and 538 register damage too early. Excluding slots with estimated early risk above 15% gives 282 hits and 418 false alarms in 700 rounds, median successful lead 516 ms. Observed 40.3% exceeds predicted 27.5%. This filter changes selection and needs calibration. Keep these as replay markers only.

## Raspite | Replay warnings and braking

The compact injury clock flags 920 of 1,794 rounds at the first 25% delayed forecast with at most 15% early risk. It records 355 hits and 565 false alarms, including 129 hits too early. Median successful lead is 516 ms. Expected 28.3% versus 38.6% observed. In MOUZ–Vitality Nuke R2 tick 9350, T5 misses and T4 takes damage 33 ticks later. In R3 tick 16944, T4 takes damage only after 105 ticks.

The post-kill spectator model flags a win at 80% in 480 of 1,006 rounds with 435 correct and 45 false alarms, 91.5% expected versus 90.6% observed. Median time remaining is 15.3 seconds. FURIA–Falcons Mirage R1 tick 4949 is a correct 88.9% T call. FURIA–MOUZ Mirage R10 tick 83679 is an incorrect 87.6% T call.

G2–MOUZ Vertigo R2 tick 13188. A helper who just took 45 damage slowed from 15.6 to 1.3 units per interval. Braking reduced the false arrival estimate from 10.1% to 0.3%. In player review, check the player's own damage and movement before assuming they could continue into support. Keep hidden rival locations and inferred awareness out of advice.

## Crocoite — Who can actually help?

**Spectator replay only.** On the first 75% helper-hit forecast per round, the weapons model flagged 256 of 900 eligible rounds. It averaged 79.7% and hit 214 times (83.6%), with 42 false alarms and 94 ms median lead on hits. At 50%, coverage rose to 773 rounds with 501 hits, 272 false alarms and 172 ms median lead. Use these as review bookmarks. The target is firearm damage within one second. A hit may arrive too late to save a teammate.

- MOUZ–Vitality Nuke R10, tick 82486. T3 hit CT3 at +11 ticks and CT3 still hit T1 at +13. Both hits occupy the early bin. Replay order comes from the demo.
- MOUZ–Vitality Dust2 R9, tick 74777. The forecast gave T2 an 80% chance to hit CT5. Neither modeled hit occurred within a second.
- MOUZ–Vitality Mirage R1, tick 7979. Helper 4 was moving toward an angle on rival 8. Rival 7 had just fired and dealt 27 damage to helper 4 twelve ticks later. Across the separate competing-fight test, 47 of 77 first alerts at 50% were correct, with 30 false alarms and 94 ms median lead. In 39 true alerts with multiple candidates the ranking picked the right rival 37 times.
- MongolZ–Falcons Mirage R18, tick 132762. Exposed T1 had 9 HP opposite full-health CT4. Accounting for exposed resources shifted the T forecast from .203 to .090. T lost. In Vitality–Falcons R11 at tick 87170, T won despite a .188 forecast.

**Player review.** From your own recording, pause before committing to the swing. What could you see or hear? Did your teammate confirm they could cover the angle? Check when your weapon was ready and whether your lines overlapped. Demo events and estimated sightlines cannot establish what anyone noticed or what was communicated.

## Crocoite fire — When did the help arrive?

Spectator playback only. Across 900 eligible rounds, the first 75% helper-hit alert fired in 241. Mean forecast was 79.0% and 208 hit (86.3%), with 33 false alarms and a median 94 ms to the hit. Of the 208, 148 saw no rival hit on the threatened teammate within one second, 19 landed before it, five tied and 36 came after. Absence of incoming damage cannot establish a save.

When the helper had been quiet for half a second, only 15 of 732 rounds reached 75%. All 15 hit, but nine followed the incoming damage. At 50%, 253 of 426 alerts hit against 58.8% forecast, leaving 173 false alarms and 250 ms median lead. A separate firing alert at 75% caught a report on 590 of 678 quiet-helper alerts. A gun report alone cannot establish a response to a particular player.

- FURIA–Vitality Inferno R7, tick 53993. CT4 hit T1 at +6 ticks. T4 fired at +8 and damaged CT4 at +15. The 84% hit forecast was correct. Calling it protection would overstate what happened.
- FaZe–MOUZ Overpass R23, tick 203729. Slot 3 was projected toward slot 7 but hit slot 5 six ticks later. The fresh competing-fight test flagged 47 of 715 eligible rounds at 50%, with 27 hits, 20 false alarms and 125 ms median lead. Falcons–MOUZ Mirage R25, tick 200350, was a false alarm at 73%.
- Falcons–FURIA map two Mirage R16, tick 135903. T2 and T4 had taken hits nine and three ticks earlier. The shot-weighted injury model lowered T odds from .382 to .229 and T lost. Across first 80% win forecasts it flagged 486 of 1,006 rounds, winning 440 with 46 misses. Mean forecast .917, observed .905, median 15.23 seconds to round end.

**Player review.** Freeze your recording before you swing. Did you have a clear angle when your teammate first took contact? Check whether you were ready to fire or already occupied. Use the recording and comms to separate what you could act on from what the observer learned afterward.

## Crocoite order — Review the opening hit and the reply separately

**Observer replay.** Across 900 eligible rounds, take the first crossing, choosing the highest forecast on that tick. A helper-first alert includes a helper hit with no rival hit in the following window. A same-tick exchange is unresolved.

| Alert | Flagged | Correct | False | Mean forecast | Observed | Median lead on hits |
|---|---:|---:|---:|---:|---:|---:|
| Helper first at 75% | 108 | 94 | 14 | 78.8% | 87.0% | 63 ms |
| Helper first at 50% | 545 | 349 | 196 | 60.4% | 64.0% | 109 ms |
| Rival first then helper at 50% | 23 | 16 | 7 | 52.5% | 69.6% | 63 ms to first, 219 ms to reply |

Vitality–Falcons Inferno R12, tick 96106. CT5 hit T1 two ticks later. T2 landed a reply at +13. Compare R3, tick 27776. CT3 hit T1 at +1 and T5 never landed the predicted reply within the second. The 54% and 52% estimates were close. These timings make good replay bookmarks and leave little time for a live warning.

The separate post-kill model with updated health flagged 491 of 1,006 rounds at 80% shooter-side win probability. It averaged 91.6% and won 444 times (90.4%), with 47 false alarms and median 15.45 seconds to round end on correct calls. Falcons–FURIA map two Mirage R1, tick 2313. CT3 and CT4 had taken damage one and seven ticks earlier. Adding injury and damage-weighted aim moved CT from .572 to .444. CT lost. On MongolZ–PARIVISION Dust2 R8 at 63419 the CT forecast rose from .688 to .789 after T3 took damage. CT still lost.

**Player review.** From your own recording, find the first shot you could hear or see. Was your weapon ready and your teammate in a position to help? Mark your first available angle separately from the time you fired. Check communications before inferring why a teammate waited. Observer geometry and demo events alone cannot establish perception.

## Crocoite path — Was a second fight already underway?

**Observer replay.** The physical alignment model can help find engagements worth replaying. Review the earliest qualifying tick, breaking ties by forecast. In 900 eligible rounds a 75% helper-first alert fired in 140, with 116 correct and 24 false. The average forecast was 79.9% and the observed rate 82.9%. Median lead on hits was 63 ms. Only seven correct alerts gave more than 250 ms. At 50%, 369 of 570 were correct with 201 false alarms and 94 ms median lead. A first hit alone does not establish that a teammate was saved.

The 50% rival-then-helper alert fired 43 times with 28 correct and 15 false. Mean forecast 53.5%, observed 65.1%. Typical lead was 47 ms to the first hit and 203 ms to the second. On Vitality–Falcons Inferno R12 at 96106, CT5 hit T1 at +2 and T2 hit CT5 at +13. On Vitality–MOUZ Nuke R10 at 82963, both modeled hits came at +2. Count this as an unresolved tie and a failed ordering alert.

**Post-kill context.** On NAVI–PARIVISION map three Mirage R5 at 48364, T3 missed after taking one recent hit while T5 had taken three. Adding the half-second hit count shifted T odds from .544 to .400. T lost. Falcons–FURIA map one Mirage R10 at 86612 is the counterexample. T1 had taken three hits and T odds fell from .612 to .479, but T won. Across 988 eligible rounds the first 80% shooter-side win forecast flagged 470. It averaged 91.9%, won 428 (91.1%), missed 42 and preceded round end by a median 15.13 seconds on wins.

**Player review.** Pause your recording just before the swing. Which angle was your crosshair covering at that distance? If you took several hits, check when you could break contact and whether a teammate had confirmed cover. Compare that moment with your next shot. The replay cannot tell you that disengaging would have won the round.

## Crocoite arc — Check the second angle

**Observer replay.** Pause half a second after a fresh injury. Check the original shooter's line and every other opponent's line independently. A second angle may already be open or may have opened during the retreat. The replay cannot tell which opponents the injured player knew about.

- Aurora–MongolZ Inferno R16, tick 162308. CT4's line to T3 had closed. The model gave an 87% chance of another opponent hitting T3. CT3 hit 122 ticks later.
- NAVI–FaZe Mirage R16, tick 111577. CT2 lost the line to T3. The 70% warning pointing to CT1 was a false alarm.
- Vitality–Falcons Mirage R5, tick 49217. No other line was open at the landmark. The model with movement and emissions gave a 24% chance of a delayed hit by another opponent. CT3 took one 61 ticks later. On Vitality–MOUZ Nuke R1 at 2946 the corresponding 29% forecast had no such hit.

For fresh breaks, the first 50% alternate-hit forecast flagged 42 of 726 rounds. Of these, 25 were correct, 17 were false alarms and the highest-ranked opponent matched the first alternate attacker on 21 of the 25 hits. Mean forecast 62.2%, observed 59.5%, median lead 234 ms.

A separate 20% delayed-hit forecast using proximity and aim flagged 134 rounds. It averaged 29.8%, with 46 correct (34.3%), median lead 844 ms. Of the 88 misses, 13 had an earlier hit. The high false alarm count makes this a replay filter. It would be distracting as a live warning.

**Player review.** From your own recording, pause as the original angle disappears. Which exit routes had you or a teammate actually checked? Replay the next second with comms. Mark any audible steps, gunfire or call that could have changed your choice. If there was no cue, leave the second threat in observer analysis.

### Crocoite aid — replay prompts after damage

**Spectator review only.** At the first 50% alert for an ally hitting the shooter within two seconds, 39 of 59 alerts succeeded across 726 eligible rounds. There were 20 false alarms, .644 mean forecast versus .661 observed and 344 ms median lead on hits. On NAVI–Spirit Ancient R14 tick 113770, CT3 had hit T4. Allies fired four shots and hit CT3 once. The .882 follow-up forecast landed when T2 hit CT3 after 78 ticks. T4 still died after 95 ticks. On MongolZ–NAVI Ancient R14 tick 119496 the .897 forecast missed. Help arrived after 168 ticks, beyond the 128-tick window.

For losing all enemy lines while surviving another half second in an active fight, 617 of 1,000 first alerts succeeded across 1,730 rounds (.621 forecast, .617 observed). Of 383 false alarms, 204 involved victim death. On Vitality–MOUZ Nuke R9 tick 70782 CT3 broke exposure (.659) and CT lost. In R4 tick 20692 CT3 died (.742 predicted cover) and CT won.

**Player review.** Pause your own recording at first damage. Which exit could you see? What cue, if any, told you a teammate was ready? Replay the next half second to check whether you moved before or after that cue. A teammate landing a shot does not guarantee a safe re-peek.

At the first 80% forecast for the injured side to win using armor and geometry, 947 of 1,037 alerts succeeded in 1,782 rounds (90 misses, .899 forecast vs .913 observed, median 22.36 seconds remaining on successes). Spectator context only. On MongolZ–Falcons Mirage R14 tick 102484 armor moved T win from .476 to .682 correctly. On G2–Vitality Anubis R2 tick 7900 it moved T from .380 to .239 and T won anyway. Both examples were selected for large changes outside the alert analysis.

### Crocoite buy — a plant window and a round win are separate calls

**Spectator replay.** In 1,782 eligible rounds, first 50% calls for a plant within 12 seconds hit 344/511 with 167 false alarms. Mean forecast .676, observed .673, median lead on successes 6.42 seconds. At 80%, 140/168 hit with 28 misses, .869 forecast, .833 observed and 5.70 seconds lead. At 80% for a T win, the site and clock model hit 490/552 (.880 forecast, .888 observed, 62 misses, median 45.05 seconds remaining on hits). Without sites it hit 448/503 with 55 misses. These are different alert populations.

Examples selected for large upward revisions among first calls in each outcome group.

* MOUZ–FaZe Nuke R10 tick 85333. CT1 hit T5. Adding site pressure moved T win .206 to .614. The plant forecast was .649 and the plant followed 3.39 seconds later. T won.
* Aurora–FURIA Inferno R17 tick 151993. The .860 plant forecast missed the window by .33 seconds. T still won.
* MOUZ–Vitality Mirage R13 tick 108141. CT1 hit T1. Site pressure moved T win .565 to .813 and the plant arrived after 4.48 seconds. CT won. A successful entry can still leave a difficult hold.

Projecting every opponent's movement improved escape probabilities but at the first 50% crossing yielded the same 617 hits with ten more misses (393 misses across 1,010 alerts in 1,730 rounds, .628 forecast and .611 observed). On G2–Vitality Anubis R14 tick 120644 the initial line broke but another opponent retained a line. The .934 escape call failed.

**Player review.** Pause on your own damage cue. From your radar, callouts and view, which teammate could reach the objective in time to support you? If you cross now, who can trade, and where can you hold after the plant? Check the next few seconds in your own recording. Opponent routes and inferred sightlines belong in spectator review only.

### Crocoite C4 — two different replay questions

**Spectator review.** With inventory, reinforcement timing and both current and approach aim, first 50% alerts for a plant within 12 seconds hit 372/535 across 1,782 rounds. There were 163 false alarms, .692 mean forecast vs .695 observed and median 6.48 seconds lead on hits. The clock baseline had 337 hits and 182 misses on 519 alerts. The selected rounds differ.

Two examples selected for large forecast changes when adding approach aim alone to inventory and reinforcements.

* MOUZ–Falcons Mirage R13 tick 112825. After T3 hit CT1 the plant forecast rose from .473 to .668. The plant followed 6.97 seconds later and T won.
* PARIVISION–Vitality Inferno R21 tick 219969. After T2 hit CT1 the forecast rose from .434 to .536. The plant took 30.36 seconds. T won, but the timing call missed.

**Player movement.** Among 1,771 rounds with a recent nearby enemy shot and no current line between that pair, the first 50% call for a particular player to advance toward a site by the two-second snapshot hit 119/195 (76 misses, .544 forecast vs .610 observed). For off-line steps it hit 77/116 across 1,616 eligible rounds, .542 forecast vs .664 observed. Selection at first crossing matters. Neither alert proves the player heard anything.

**Player review.** Pause your recording at damage. Which footsteps or shots can you actually distinguish? Mark your intended route and the teammate who could follow within three seconds. Replay to check whether that support arrived before you crossed. Keep inferred enemy aim and projected routes out of player advice.

### Crocoite echo — review the start of the turn

**Spectator replay.** In 1,640 eligible rounds with a recent shot from the nearest opponent, first 40% alerts for closing the yaw gap within half a second hit 466/889 with 423 false alarms (.528 forecast, .524 observed). Examples below select the highest-scoring hit and miss.

* MongolZ–Falcons Mirage R23 tick 171837. CT2 narrowed the angle toward T1's previous position as forecast (.879). CT2 did not shoot in that half second.
* FURIA–MongolZ Dust2 R17 tick 159369. T3 failed to narrow the angle toward CT2 despite a .916 forecast.

**Postplant check.** With a quiet listener and no sampled line, 25.4% turned toward a footstep versus 19.7% in an earlier interval. Reset the 12-degree threshold eight ticks after emission to avoid credit for partial progress. Early yaw then improved Brier .174740 to .169160. First 40% calls hit 145/289 in 656 rounds, 144 false alarms, .512 forecast vs .502 observed and median 203 ms lead on hits. NAVI–Spirit Ancient R1 tick 8019 CT5 turned toward the bearing after 36 ticks. FURIA–Vitality Overpass R9 tick 81259 CT2 turned away after 35. These short leads favor slow replay.

**Player review.** In your recording, pause just before the sound. Was your crosshair already moving? Replay with and without audio. Mark when you first changed direction and what you could actually see or hear. A turn alone does not establish that you detected a particular opponent.

### Crocoite onset — when does the hold break?

**Spectator review.** Among 1,792 rounds with eligible quiet teammates, first 50% calls for any turn hit 102/183 with 81 misses, .546 forecast versus .557 observed and 250 ms median lead to the sampled crossing. First 35% calls for turning in the shooter's direction hit 132/327 with 195 misses, .398 forecast versus .404 observed and 250 ms median lead. Highest-scoring hit and miss among first 25% directional calls follow.

* FURIA–Vitality Inferno R19 tick 162869. CT3 turned toward T3's bearing by +16 ticks (.611). CT3 did not fire in the next half second.
* PARIVISION–Aurora Dust2 R1 tick 7395. CT5 did not cross the threshold in either direction (.572 toward T3).

Postplant, first 35% calls after a step hit 91/211 in 640 eligible rounds, 120 misses, .420 forecast versus .431 observed and 203 ms median lead. Treat this as a replay cue. On MOUZ–Falcons Dust2 R17 tick 139150 T4 turned toward CT5's step at +25 ticks. A turn two ticks after a shot on NAVI–Spirit Ancient R15 tick 121384 is too fast to attribute confidently to that shot.

For injured-side wins, first 70% calls with all-player pressure hit 1,210/1,432 in 1,798 rounds. There were 222 misses, .839 forecast vs .845 observed and 29.04 seconds median remaining on hits. The report baseline had 1,195 hits and 232 misses on a different set of 1,427 alerts.

**Player review.** Pause before a sound you can identify in your own recording. Mark the angle you were holding and the teammate covering your next move. Replay slowly and check whether you left the angle, then where you aimed. The first decision is easier to predict than the second. Keep hidden positions out of this review.

### Reading the first exchange

Spectator replay only. On a nonfatal report, the first ≥70% call that the victim dies and shooter survives within two seconds hits 308/392 times across 1,784 eligible rounds (84 misses, 74.4% forecast, 78.6% observed). Other players may die too. After HP-exhausting damage, the first ≥25% teammate trade call hits 144/315 across 1,578 rounds (171 misses, 44.3% forecast, 45.7% observed, median successful lead .539 s). On Dust2 FURIA–MongolZ R5 tick 53801 CT5 kills T5 and T4 trades 16 ticks later (.938). On Nuke MOUZ–FaZe R2 tick 15123 T5 kills CT3 with no trade despite .810.

Among initially steady, quiet teammates still active at +32 ticks, compare turning toward the shooter before firing against holding without turning or shooting. Matching range within 300 units, yaw gap within 30° and recent travel within 24 units leaves 216 rounds. Subsequent firearm damage to the shooter at +33…128 ticks occurs 5.79% versus .81% (+4.98 points [2.02, 7.81]). Death is 3.01% in each group with substantial uncertainty. Survivor selection and unmeasured cues prevent causal advice.

A 35% turn alert gets 132/327 right and only 15 of those 132 subsequently hit the shooter. On Mirage Spirit–Vitality R5 tick 32489 T3 turns at +8 and fires at +69, hitting CT1. On Inferno FURIA–Vitality R19 tick 162869 CT3 turns at +16 without firing. Demo geometry cannot establish perception. For player review ask “When your teammate took damage, what could you actually see or hear, and which angle would you leave uncovered by turning?”

### Crocoite role — a useful replay pause can still be a late warning

**Spectator timing.** Among the 308 correct ≥70% victim-only calls, just 107 lead death by at least 250 ms. Median lead is 188 ms. The shooter gets the kill on 253. If delivery takes 250 ms and already resolved calls are dropped without replacement, only 106/167 remaining calls succeed (74.4% forecast, 63.5% observed). At 500 ms it is 39/83. These are simulated delays.

The new timing model explicitly targets the victim dying after 250 ms and by two seconds with the shooter surviving. The first ≥45% call occurs in 255/1,784 eligible rounds, 147 hits and 108 misses, 48.7% forecast against 57.6% observed, median successful lead 406 ms. Direct binary prediction at the same cut gets 162/305. At ≥35% the timing model reaches 1,177 rounds but gets just 505 right. On MongolZ–Vitality Mirage R7 tick 57917, CT4 hits T1 and T1 dies 36 ticks later (.590). In R9 tick 71907 CT2 hits T5, who dies after only 11 ticks (.628). That counts as a timing miss. Treat these as review candidates.

**Teammate support.** First ≥50% call for a particular teammate damaging the shooter within two seconds succeeds 441/718 times (277 false, 64.9% forecast, 61.4% observed). Among teammates without a shot in the previous 32 ticks, 291/519 succeed versus 63.2% forecast. A new reaction cannot be inferred from subsequent damage alone.

**Round commentary.** At the first report where the blend differs from direct by at least four points, 620/1,798 rounds qualify. The side receiving the increase wins 307 (49.5%, direct 43.0%, blend 48.4%). The predicted favorite changes in just 79. Brier improves .00427 [.00051, .00819], team .00451 and map .00394 on separately selected cases. At six points there is no clear improvement. Both forecasts use the same injury. Their difference cannot be attributed to the play.

- Spirit–MOUZ Mirage R28 tick 257352. CT4 hits T2. The two-second model flags T2 and CT1 at 75% and 68% death risk. Both die, as does T3. The blend gives T 50.9% versus 34.5% direct and T wins.
- NAVI–G2 Ancient R3 tick 17358. CT4 hits T5. T2 and T5 are both forecast at high risk but nobody dies in the window. The blend lowers T to 38.1% from 50.1% and T wins.

Keep enemy risks in spectator analysis. For the player’s own review, pause at the first cue available from their perspective. Ask “Which teammate could you cover without leaving your current angle, and what information did you have before turning?” Estimated geometry and recorded sounds cannot establish awareness.

### Crocoite pulse — who can answer the hit?

Spectator replay at +16 ticks. First ≥50% any-helper call gets 318/466 right across 1,718 rounds, 148 misses, 69.2% forecast vs 68.2% observed. Median lead 203 ms, only 143 hits lead by ≥250 ms. At ≥70%, 169/227 succeed against 81.5% forecast. Trade calls at ≥15% give longer median lead (938 ms) but only 63/283 hit.

On MongolZ–Vitality Mirage R2 tick 18584, CT3 hits T5. T5 dies at +18, an ally damages CT3 at +35 and trades at +68. On NAVI–G2 Dust2 R4 tick 34141, CT1 hits T3. T3 dies at +20 and support lands at +22, yet CT1 survives the window. Both had estimated trade chances above 33%.

Round-weighted subsequent support rates are 32.5% for teammates opening fire in +1…16 after no shots over −31…0, 21.1% for continuing shooters and 5.3% for those silent during the update. Selection and prior commitment matter. For player review use only their own perspective. Ask “Were you already committed before the hit, and what did you see or hear that changed your angle?”

### Crocoite relay — separate the trade from the trader

When a trade happened and at least two teammates were eligible, the highest-ranked ally was correct 79.5% of the time across 321 rounds. Picking the nearest teammate to the victim got 73.7%, nearest to shooter 71.2%. This retrospective comparison skips every fight without a trade.

At the first ≥25% call for **a specific teammate** in each round, the model called 130/1,718 rounds. It named 52 traders correctly, five trades came from someone else and 73 calls had no trade. Mean forecast 33.4%, observed 40%. Median lead on correct calls was 508 ms and 41 led by at least 250 ms. Calling **any trade** at ≥25% reached 224 rounds with 86 hits and 138 misses. For first supporting damage with at least 250 ms lead, the ≥25% timing call got 255/763, with 105 too early and 403 absent.

Spectator examples use impact ticks. On MOUZ–FaZe Overpass R19 tick 160625, CT3 hits T3, T3 dies at +19 and T4 trades at +23. The correct T4 call leaves only seven ticks after the update. On NAVI–Spirit Ancient R12 tick 81566 the model gives T2 a 56% chance, but CT4 survives. On FURIA–Falcons Mirage R16 tick 125435 it names T5 and T3 gets the trade instead.

For player review, replay only the player’s perspective. Ask “Before contact, which teammate could you follow into the angle? When they fired, how long would it take you to get a shot?” Do not infer unseen positions or hearing from spectator estimates.

### Crocoite tempo — pause before a second player dies

Spectator analysis at +16. Among living players outside the reported duel, the first ≥50% death call per round gets 149/224 right with 75 misses across 1,718 eligible rounds. Mean forecast 63.5%, observed 66.5%. Median successful lead 250 ms. On NAVI–Spirit Ancient R19 tick 147289, CT1 hits T1 and the model flags CT2 at 88%. CT2 dies 54 ticks after the update. On MIBR–B8 Ancient R4 tick 22074, it flags T1 at 83% and T1 survives the window.

Requiring more than half a second of lead changes the target to death at +49…128. Explicit timing improves Brier from .027567 to .026586 versus scaling ordinary death risk by the training fraction of late deaths. At ≥20% the first call hits only 51/243, with 56 early deaths and 136 survivors. Forecast 22.9%, observed 21.0%, median successful lead 1.016 s. On MOUZ–Vitality Mirage R3 tick 23091 T5 dies 57 ticks after the update. On Dust2 R9 tick 63674 CT5 dies exactly 32 ticks after it, too early by one tick. Use these to find review clips. The false call rate is too high for live warnings.

Before the exchange resolves, review the player’s own POV. Ask “Which angle were you responsible for when your teammate made contact? What made you stay or turn?” The spectator model can rank risks but cannot establish who noticed whom.

## When the C4 can follow the entry

Spectator review only. Start a quarter second after the hit with both players alive, before a completed plant and with no C4 selected at impact. At the first forecast of at least 70% for a plant in the next 12 seconds, the timing model flags 139 of 1,691 rounds (8.2%). It hits 108, averaging 78.8% forecast versus 77.7% observed, with median successful lead 7.21 seconds. Of 31 false calls, 17 complete after the deadline but within 20 seconds. Team and map refits hit 97/126 and 95/124. The 80% threshold gives 51/60. These thresholds are exploratory.

- Vitality–MOUZ Nuke R12, tick 100256. The forecast is 84%. Plant follows in 7.73 seconds and T wins.
- Vitality–Falcons Inferno R9, tick 75927. The forecast is 79%. The plant arrives in 13.02 seconds and T loses.
- G2–Spirit Mirage R10, tick 82383. The forecast is 86%. T wins without planting. A missed plant forecast can still describe a successful push.

For commentary, describe the opportunity and leave the outcome open. “The bomb can follow this push. Watch whether the first player through can cover the crossing.” For individual review, hide the spectator score and enemy positions. Ask the carrier “What did you see or hear from your teammates that told you it was time to cross? Who did you expect to cover you?” Check their POV and available comms before attributing a decision.

## Is the plant still the likely finish?

The first ≥50% forecast of a T elimination win without planting within 12 seconds hits 61/84 in 1,716 eligible rounds. Forecast 73.0%, observed 72.6%, but median useful lead is just 0.422 seconds. This is often a recap of the last duel.

For earlier commentary, use a separate model targeting an ending more than two and at most twelve seconds away. At ≥40%, the first T elimination call hits 11/30, with six endings too early and seven still open. It averages 50% against 36.7% observed. Median lead among hits is seven seconds. Use this to select clips, not to announce a winner.

- Vitality–Falcons Inferno R22 tick 192946. The 43% T clearance call lands 4.14 seconds before the final CT death.
- Vitality–Spirit Nuke R21 tick 183171. A 50% clearance forecast misses. T plants 10.20 seconds later and wins anyway.
- Vitality–MOUZ Nuke R13 tick 121530. The model gives 61% to a plant in the later window. T eliminates the defense 11 ticks later.

Spectator prompt for a replay pause — “Do they need to chase the last fight, or can they cover the plant?” In the player's POV, ask who had the bomb according to their HUD, what their teammate called, and which angle they could actually cover. Do not infer an enemy location or a heard footstep from the model.

## Was the defender already moving?

Spectator only. At the first qualifying hit plus 250 ms with ten alive, pick the most likely eligible defender outside the duel to make a sustained shift toward the victim's nearer site. The simpler movement model at ≥60% flags 227 of 1,065 rounds, hits 169 and misses 58. Mean forecast 75.9%, observed 74.4%. Team and map refits hit 172/224 and 171/225. Median time to the second confirming sample is 2.75 seconds. Movement can start before the forecast.

In 183 calls the defender had already made over 75 units of relative route progress from −32 to −1 ticks. Those hit 145 times. The other 44 hit just 24 times against 69.8% forecast. With no positive prior progress and over 75 units gained from −1 to +16, the model hits 14 of 22. That small subset is worth reviewing.

- FURIA–Vitality Overpass R13 tick 128980. CT5 switches from losing 113 units of relative ground to gaining 321. The model gives 66%. The shift is confirmed 3.75 seconds later.
- Spirit–MOUZ Mirage R46 tick 420741. CT4 gains 206 after no prior progress. The 75% call misses, although a different defender shifts.

On the replay, rewind half a second before the hit. Ask “Were you already leaving your angle? What changed your plan, and who was covering the position you left?” Check the player's view and available comms. Avoid attributing the movement to a footstep or gunshot from demo timing alone.

## Can the teammate answer in time?

Spectator replay bookmarks only. A turn toward the hit is a weak call. For defenders previously moving away, the top ≥40% reversal pick hits 35/84 across 709 eligible rounds. Average forecast 47.5%, observed 41.7%. Of those 35 hits, 27 still meet the reversal definition at +192.

On 898 openings with a nearby supporter lacking an estimated open line, the sequence model's top ≥30% counterfire call hits 64/190. It averages 40.5% forecast against 33.7% observed and misses 126 times. Median successful lead is 0.79 seconds. In 43 hits the victim has already died or dies on the same tick. Only 19 hits precede both victim death and new gun damage to the supporter. Avoid promising a rescue.

- Vitality–MOUZ Dust2 R18 tick 154532. CT2 hits T4. The T5 counterfire forecast is 62%. T5 damages CT2 42 ticks after the update, before fresh damage to T5. The victim survives the window.
- FURIA–Vitality Inferno R12 tick 98389. CT3 hits T5. T5 dies ten ticks after the update. T1 hits CT3 eight ticks later and completes the trade within the window.
- Vitality–MOUZ Nuke R4 tick 20708. T1 hits CT3. The model gives CT5 a 38% chance of answering. CT3 dies three ticks later and CT5 never damages T1 in the window.

For a player review, rewind before the damage and use only the player's view and available comms. Ask “When your teammate made contact, could you swing with them? What did you know about their angle before you committed?” Check whether the first realistic opportunity came after the teammate died.

## Could a short peek open a shot?

Spectator review at +16. The top ≥35% first-responder call fires in 121/898 openings. It picks a first responder 51 times with 70 false calls. Mean forecast 46.0%, observed 42.1%, median successful lead 0.69 seconds. Only 16 correct picks hit before the victim dies and before taking fresh gun damage themselves. At ≥45% the model gets 29/57 with 0.63 seconds median lead. Count a tied first hit as correct for clip review.

- Vitality–Falcons Mirage R14 tick 135266. CT2 hits T5. The model gives T1 a 40% chance of being first to answer. T1 hits CT2 39 ticks later. T5 survives the forecast window.
- Vitality–Falcons Mirage R18 tick 161286. CT4 hits T5. T5 dies four ticks after the update. T2 answers 47 ticks after the update and trades CT4 within the window.
- Vitality–MOUZ Nuke R15 tick 136088. The model picks T4 at 36%. T2 dies 16 ticks later and T4 never damages the shooter in the window.

For the player's review, pause before the hit and hide spectator overlays. Ask “Where could you stand to cover your teammate's first step? Would that expose you to another angle?” Then check the actual view. A hypothetical ray through a nearby gap cannot tell us the player knew where to aim.

## Crocoite | Did cover arrive before the kill?

Use this as a spectator replay filter. At a 20% threshold the calibrated single-task model selects one teammate in 56 of 898 openings (6.2%). It predicts 27.0% on average. Only 17/56 get the pre-death line (30.4%), with 14 aligned and unflashed. Of 39 false alarms, four get a late line within the second. Median lead on successes is 0.25 s. Keep live alerts off.

Two spectator examples use the nine-head forecast at the update.

- Vitality–Falcons Mirage R14 tick 135266. T1 gets 39% for a line before T5 dies. The first sample 16 ticks later shows an aligned line. T1 damages CT2 another 23 ticks later.
- Vitality–MOUZ Nuke R15 tick 136088. T4 gets 26%. At the next sample, T4 has the line on CT4 on the exact tick T2 dies. That misses the deadline. T4 does not damage CT4 in the window.

For player review hide the overlays and pause before contact. Ask “When your teammate stepped out, how long would it take you to cover the same angle? What did you actually hear or see?” Replay their view before suggesting a spacing change. A late line alone cannot establish a mistake.

## Crocoite | Watch the next half-second

Spectator review only. Take the earliest threshold crossing per opening, then highest probability and lowest slot for ties. At 20% the counterfire model picks 91/898 openings. It expects 33.5% hits and gets 27/91 (29.7%), leaving 64 false alarms. Twenty hits precede the victim's death and seven come at or after it. Median successful lead is 15 ticks. Among players outside the original duel a 50% threshold for dealing any firearm damage in two seconds gets 159/278 with mean forecast 63.8% and median lead 18 ticks. Those are replay bookmarks, too noisy and late for live instructions.

- Vitality–MOUZ Dust2 R18 tick 154556. T5 has an estimated line to CT2 and a 31% forecast of answering within half a second. T5 hits CT2 18 ticks later while T4 is still alive.
- FURIA–Vitality Inferno R12 tick 98389. T1 has no estimated line at the update. T5 dies ten ticks later. T1 answers CT3 eight ticks after that. The model's 35% reply forecast covers both timings. A hit after death is not automatically a trade kill.
- Vitality–MOUZ Nuke R15 tick 136088. T4 gets a 25% reply forecast and never hits CT4 in the window. T2 dies 16 ticks after the update.

Player review should start with their own view and sound. Ask “When did you first have a reason to turn? What other angle were you holding then?” Hide remote events and opponent positions. Never infer audibility or blame a player for missing a cue based on these logs.

## Crocoite | Who is exposed outside the opening duel?

For spectator replay, take the earliest update crossing the threshold and select the highest risk among players outside the initial duel. The event is death to the top-ranked opponent within two seconds before plant or round end. At 50%, 66 of 898 openings trigger. The mean estimate is 57.6% and 37/66 are correct, with median lead 0.25 seconds. Of 29 errors, eight die to a different source and 21 do not die in the window. At 30%, 50/170 are correct against a mean estimate of 42.7%. This wider filter is overconfident.

Examples at the 30% setting, using side-relative slots.

- Vitality–Falcons Mirage R10 tick 91117. T2 has a 36% forecast of dying to CT2. It happens 11 ticks later.
- Vitality–MOUZ Nuke R13 tick 119566. T2 has a 47% forecast of dying to CT4. T2 takes damage but survives the window.
- Vitality–MOUZ Dust2 R11 tick 92774. CT5 has a 48% forecast of dying to T1. CT5 dies 73 ticks later to a different opponent.

For player review, hide the threat overlay and replay the original view. Ask “When you turned, what did you expect to happen next? Which angle were you leaving?” Compare the answer with available cues. Never identify a screened opponent from the spectator forecast or infer that a turn proves a sound was heard.

## Crocoite | Where did the player turn after gunfire?

Use a spectator replay with the observer's original view. Mark the shot, then check where the observer is aiming 16 and 32 ticks later. Measure a turn as a reduction of at least 12 degrees in aim error toward the original bearing. The shooter may already have moved. An open line and a hit are separate events.

Taking the first 30% alert per round gives 135 calls in 837 matched rounds (16.1% coverage). The model forecasts 40.2% on average, but only 39/135 turn by the half-second sample. There are 96 false alarms and seven recorded replies to the shooter within two seconds. The half-second interval is the forecast horizon, not measured reaction latency.

- Vitality–MOUZ Nuke R2 tick 9315. T4 has a 42% forecast of turning toward CT2. T4 misses the turn threshold at +16 but meets it at +32. T4 does not damage CT2 within the window.
- Vitality–Falcons Anubis R15 tick 135850. T5 has a 30% forecast of turning toward CT1. T5 misses the threshold at both samples but later damages CT1.

For player review hide the spectator information. Ask “What were you holding when the shot happened? What could you hear or learn from your teammates? If you turned, who could cover the angle you left?” Avoid treating a logged shot as proof the player heard it.

## Relief · trade review

Spectator only. First 30% trade flag covers 102/1,707 rounds. Of 50 correct calls, 42 lead the kill by at least a quarter-second and median lead is 36.5 ticks (0.57 s). Of 52 misses, 24 still deal damage. The selected forecasts run low. Use clips for review and avoid announcing certain kills.

- Vitality–Falcons Anubis R11, tick 93803. CT3 just killed T4. T2 has an estimated line and a 39% trade forecast. T2 gets the trade 28 ticks later.
- NAVI–Spirit Dust2 R19, tick 185359. CT1 has killed T4. T1 has a similar 39% forecast and deals damage but dies without the trade.
- Vitality–MOUZ Nuke R20, tick 171585. CT2 turns 46 degrees. CT1 lines up within 4.3 degrees of the old point by +32 and is still aligned at +48. This is a geometric overlap. Check the replay before describing coordination.

Player prompt, without spectator locations or probabilities. “Pause when your teammate goes down. What did you see or hear? Can you swing while your teammate’s information is fresh? Who covers your original angle if you move?”

## Escrow · before the responder fires

Spectator review only. The first 30% responder-kill alert covers 303/1,706 eligible rounds. Mean forecast 38.7%, observed 120/303 (39.6%), 183 misses. Median lead to a correct kill 26 ticks. Of those 120 kills, 38 are exact trades and 66 leave the original holder alive at the preplant deadline. Another opponent kills the responder within two seconds in 16 cases.

- Vitality–MOUZ Nuke R20 tick 175664. CT3 has no estimated clear line to T4 at the alert. T4 kills CT1 26 ticks later. CT3 trades 19 ticks after that. CT loses the round.
- Spirit–MOUZ Mirage R10 tick 82761. T2 has an estimated line to CT3 and kills CT3 21 ticks later. T3 survives the forecast window. Calling this a failed trade would miss the point.
- FURIA–Vitality Overpass R21 tick 192615. CT1 kills T2 after 14 ticks. CT2 survives the initial window, but another opponent kills CT1 87 ticks after the kill.
- Vitality–MOUZ Nuke R14 tick 125392. CT3 has a 34% forecast of killing T5. CT3 deals no damage to T5 in the window. CT still wins.

For player review pause before the swing. Ask “What could you see or hear from here? Could you help your teammate while they were still fighting? Where could you get back into cover after firing?” Keep hidden locations, future outcomes and the spectator score out of the prompt.

## Contest · an exchange somewhere is not a named trade

Spectator review. At a 20% threshold the compact forecast flags 402/1,706 rounds. First alert only. Mean 23.2% vs 110/402 exact trades, 292 misses. Median lead to the first death is 12 ticks and to the return kill 51.5 ticks among hits. Only 44 hits lead the first death by at least 16 ticks. Of 110 hits just 63 start with the original duelists.

- Spirit–MOUZ Nuke R12 tick 108527. T5 and CT4 are the original pair. CT4 kills T5 after 18 ticks. T4 kills CT4 after 58 ticks from the alert.
- Vitality–MOUZ Dust2 R9 tick 74769. The initial pair is T2 and CT5. T4 kills CT5 after 22 ticks, then CT4 kills T4 at +70. Correct trade event, different first killer.
- Spirit–MOUZ Dust2 R13 tick 127969. A 21% trade forecast, followed by no deaths within the window.

For player review ask “Who can actually swing with you? If your teammate is taking a different fight, which angle can you cover before you commit?” Avoid revealing spectator-only positions. A demo cue is no guarantee of perception.

## Trio · who could return the kill?

Spectator review only. With geometry in both stages, 165/832 first alerts at 10% get the exact triple. There are 667 misses. Median lead among hits is 13 ticks to the first kill and 50 ticks to the response. Use these as replay search suggestions. Never announce that the exchange will happen.

These clips use the separate response-only geometry ablation, which freezes the initial first-pair model. The predicted responder lacks an estimated current line, but a lateral eye probe clears. The probe does not tell us the path taken.

- Vitality–MOUZ Dust2 R17, tick 148794. CT5 kills T3 after 16 ticks. T5 gets CT5 at +36. Forecast 14%.
- Vitality–Falcons Anubis R15, tick 135936. CT1 kills T5 after 17 ticks. T1 gets CT1 at +64. Forecast 20%.
- Vitality–MOUZ Nuke R1, tick 2933. The 10% CT2 / T3 / T1 prediction misses. The window has only a T-side casualty.

For player review hide opponent locations and future events. Ask “Could you reach a supporting angle while your teammate was fighting? What did you know before moving? Where could you stop without exposing yourself to a second angle?”

## Clearance · replay the opening and its cost

Spectator only. The half-second opening model flags 364 rounds at 30%. Mean forecast 42.2%, observed 149/364 (40.9%). Of 215 misses, 95 lost follow-up. A brief earlier line can disappear by the checkpoint.

- Vitality–MOUZ Nuke R11 tick 89059. CT3 has a 53% opening estimate against T4. The line clears at both +16 and +32 and CT3 damages T4 within the study window.
- Vitality–MOUZ Nuke R16 tick 145083. CT3 gains the line to T2 at +32, deals damage and dies within the window.
- Vitality–MOUZ Dust2 R5 tick 35983. T3 has a 43% opening estimate against CT1. No line appears at either sample. The participants remain alive at +32.

The separate 20% triple alert gets 85 right and 162 wrong, including 10 different trades. Median lead to the first death among hits is just eight ticks. Use it to find clips.

Ask the player “What made you move into this angle? Could you stop short, or could a teammate cover the next angle while you fired?” Avoid disclosing unseen opponents or describing a geometric probe as a safe path.

### Crocoite Break — a half-second replay cue

Spectator only. At the first 80% crossing in each round, the line was blocked with both players alive 173 times in 203 calls across 1,769 eligible rounds. Mean forecast 84.3%, observed 85.2%. Of 30 misses, 15 involved a casualty, 14 retained the line and one lost eligibility. Lead to assessment is 32 ticks. Only 44 calls met the exposed-player movement test. Avoid saying someone chose to retreat.

Examples at the broader 60% threshold, Vitality–MOUZ Nuke, zero-based demo slots.

- R4 tick 20514. The 79% estimate for slot 3 losing the line to slot 7 comes through at +16 and +32. Moving slot 7 alone suffices in the frozen geometry.
- R16 tick 143875. The 63% call fails. The line to slot 0 closes at +16 but returns by +32. Slot 0 subsequently takes damage from slot 6 and dies in the window.
- R14 tick 125376. The 70% call fails because slot 4 dies before the checkpoint.

Player review prompt using only their own POV and comms — “When you moved after the shot, what angle could you still hold? What did you know about who could cover your next peek?”

### Crocoite Take — did someone else get the angle?

Spectator replay finder, one call per round. At the first 30% crossing for a named teammate, the competing model flags 142 of 1,199 eligible rounds. It gets 66 right (46.5% against 46.6% forecast). Median lead to the sampled opening among hits is 16 ticks, a quarter second. Of 76 false calls, 18 named players do get a line but miss the handoff definition, 58 never show a line at either checkpoint and seven of those involve a casualty by +64. Team and map refits get 61/131 and 62/126. Among the 66 hits, 43 deal later damage to the opponent and 18 take it, possibly both. None makes a qualifying return kill in the window.

Review these zero-based slots at the +32 decision clock.

- Vitality–Falcons Mirage R2 tick 30647. Slot 7 has a 79% estimate to follow slot 8. The line to slot 0 opens 16 ticks later. Slot 7 deals damage without taking any back from that opponent in the remaining window.
- Vitality–Falcons Inferno R1 tick 8576. Slot 0 follows slot 1 after 32 ticks. The frozen geometry attributes the opening to slot 6 moving. Slot 0 takes damage and dies. A new line can be dangerous.
- Vitality–MOUZ Nuke R3 tick 16075. Slot 2 is forecast at 38% to follow slot 4. Neither checkpoint shows the predicted line.

After observing a handoff, the separate 60% clean damage alert gets just 21 of 37 right in 197 eligible rounds despite a mean forecast of 73.5%. Keep this out of live advice. For a POV review ask “Where did you expect your crosshair to meet the angle? What did your teammate call before you stepped out?” Use only the player's own view and known communications.

### Crocoite Preaim — first hit from a screened angle

Spectator replay search only. At +32, look for a teammate of the original duelist on a side with no current line to the opponent. The question is whether that teammate will deal firearm damage to that opponent before taking any from them during the next 96 ticks or until preplant closure. A qualifying hit need not have a sampled opening.

The reduced two-stage model at the first 40% crossing in each round gives 93 calls in 1,199 eligible rounds. It gets 54 right (58.1% against a mean 51.3% forecast). Nine lose the exchange and 30 have no strictly ordered damage. Median lead on hits is 31.5 ticks. Team and map refits get 53/90 and 55/97. These are exploratory thresholds with limited coverage.

The separate frozen-crosshair forecast gives 46 hits in 77 calls at the same cutoff, 52.2% mean forecast and 32 ticks median lead. Nine lose and 22 have no pair damage. Review these examples from that model using zero-based slots and the +32 decision tick.

- Vitality–Falcons Mirage R2 tick 30647. Slot 7 following slot 8 gets a 68% estimate against slot 0. A line appears 16 ticks later and damage lands at +36 relative to the call.
- Spirit–MOUZ Dust2 R1 tick 12025. Slot 7 gets a 48% estimate against slot 4. Neither checkpoint shows an opening. Slot 4 hits slot 7 after 40 ticks.
- Vitality–MOUZ Dust2 R14 tick 126291. Slot 3 gets a 46% estimate against slot 7. Neither player damages the other during the window.

For player review, use only their own POV and available comms. Ask “What were you expecting to see as you cleared that corner? Did you have to correct your aim before firing?” Keep opponent position, unseen movement and model probabilities in spectator analysis.

### Crocoite Dense — the first clear frame

At +32 the early 30% sustained handoff alert gets 42 of 98 first calls right. Of those, 22 teammates hit first and eight are hit first. Median lead to the second aligned sample is 20 ticks. A handoff alone offers no guarantee of damage.

Wait for the first clear sampled line before damage and the question changes. In 538 eligible rounds, a 60% first-hit threshold on the full board model flags 119. It gets 83 right (69.7% observed, 70.5% mean forecast). Of 36 false calls, nine lose the race and 27 have no strictly ordered pair damage. Median lead among hits is 20 ticks, about 0.31 seconds. Teams get 78/107 and maps 70/98. Use this to select spectator clips. It gives little time to react.

- Vitality–MOUZ Dust2 R2 tick 9730. Slot 2 gets a 70% forecast against slot 6 and hits 27 ticks later.
- MOUZ–FaZe Nuke R16 tick 134208. Slot 8 gets 67%, but slot 2 deals damage five ticks later.
- Vitality–Falcons Inferno R13 tick 118725. Slot 3 gets 73% against slot 5 and neither damages the other during the window.

In player review, use only their view and available calls. Freeze before the corner and ask “Where do you expect your crosshair to be when you stop? Which angle did your teammate say they had?” Then replay their actual turn.

### Crocoite Front — which player joins a fight next?

Spectator replay search at shot +32. Consider live players outside the starting pair with no current clear line to any enemy. At the first 50% threshold crossing per round pick the highest probability at that tick. The forecast is firearm damage given or taken before the preplant deadline, up to 96 ticks ahead.

- Strict development calls cover 407 of 1,507 rounds. Mean forecast 66.4%, observed 270/407 (66.3%). Median lead on hits is 33 ticks, with 143 at least half a second ahead. Of 137 misses, 51 have no shot recorded from the named player. Team and map refits get 270/411 and 268/405.
- Of 270 hits, 138 involve the original opponent at the first damage tick. The other 132 first engage someone else. Only three of those later exchange damage with the original opponent. Avoid claiming an incoming trade. A separate original-opponent alert gets just 14/30 right at the same threshold.
- Forcing one name every round at the first eligible clock reduces accuracy to 21.1%. Without forward projections the same-clock accuracy is 19.4%. Keep an abstention option.

Vitality–MOUZ Nuke, zero-based slots, decision ticks.

- R1 tick 2946. Slot 0 has a 91% forecast. Damage comes 14 ticks later. Slot 0 dies after 63 ticks.
- R11 tick 89059. Slot 7 has a 72% forecast and deals damage 53 ticks later.
- R3 tick 16173. Slot 2 has a 67% forecast and fires, but no damage involving slot 2 follows in the study window.

For POV coaching, ask “What could you hear before you moved? Which angle did you expect to clear first?” Check the player's own replay and available communications. Keep the unseen opponent and the predicted fight in spectator commentary.

## Route | Freeze before the second fight

Spectator review only. At the first screened nonduelist with at least 50% joint probability for one opponent, strict development produces 316 calls in 1,507 rounds. Mean forecast 62.0%, actual 203/316 (64.2%). Thirteen involved someone else and 100 had no firearm damage exchange. Of the correct calls, 78 involved an opponent outside the original duel. Median lead 25 ticks (0.39 s), with 153 correct calls at least 16 ticks ahead. Team refit 205/331 and map refit 201/324. Use a replay pause, not a live instruction.

* Vitality–Falcons, map 2 Anubis, round 9, tick 78100. Freeze on slot 9. Slot 3 was the predicted next exchange at 54%, despite slot 4 being the original opposing duelist. Damage followed with slot 3 after 28 ticks.
* Vitality–Falcons, map 3 Mirage, round 16, tick 146601. Slot 4 drew a 77% call for slot 5. Slot 8 was first after 54 ticks.
* Vitality–MOUZ, map 1 Nuke, round 3, tick 16173. Slot 9 drew a 70% call for slot 2. No exchange before cutoff.

For the player, hide the overlay and replay only their own view and available audio. Ask “What did you see or hear before moving? Which angle did you expect your teammate to cover? Where could you stop if the call was wrong?” Leave missing comms unknown. The forecast cannot tell us that changing the move would have won the round.

## Cost | Two pauses for a trade review

**Spectator, before either kill.** At the first 10% three-player call in each round, 61/238 strict calls got the victim, killer and returning teammate right. The model averaged 15.45% against 25.63% observed. Eight more had the wrong returning teammate, 42 had the named death without a return and 127 missed the named death. Coverage 238/1,507. Correct calls led the first death by a median seven ticks and the return by 32 ticks. Only 12 led the first death by at least 16 ticks.

**Spectator, pause on the kill feed.** Using the conditional model at 50% yields 67 flags across 1,277 eligible rounds. It names 39 responders correctly, misses the responder on two trades and finds no qualifying trade on 26. Mean forecast 63.85%, observed 58.21%. Median lead to correct returns is 18 ticks (0.28 s), with 21 at least 16 ticks ahead. Teams 38/58 and maps 45/61. The blended model at the same cutoff gets 22/30 with narrower coverage. Keep the forecast overlay out of player review.

* Vitality–Falcons, map 3 Mirage, round 19, tick 174792. Slot 6 kills slot 2. The model gives slot 4 a 62% chance of answering. Slot 4 gets the return 28 ticks later.
* Vitality–Falcons, map 1 Mirage, round 3, tick 20571. After slot 5 kills slot 2, the forecast favors slot 4 at 65%. Slot 1 gets the return 79 ticks later.
* Vitality–Falcons, map 1 Inferno, round 11, tick 90569. Slot 6 kills slot 3 and the 52% call for slot 0 expires without a return.

**Player POV.** Rewind before the first death. Ask “When did you last have a line to help your teammate? What could you confirm from your view, the kill feed or a call? Was your crosshair already set before the kill?” Check the player's own footage before drawing conclusions. A missed trade inside this short window does not establish a mistake.

## Feed | Replay the second angle

At each qualifying gun death, check the killer's exposure again after 16 and 32 ticks. All three forecasts expire 96 ticks after the kill or earlier at plant or round end. Take the first chronological 50% named call across all kills in a round, breaking simultaneous calls by confidence.

In strict development the kill-only rule flags 317/1,780 rounds, with 217 correct names, 21 other responders and 79 without a return. Median correct lead 24 ticks. Allowing updates flags 510 rounds (28.7%). Of those, 322 name the correct teammate, 36 get a different responder and 152 have no qualifying return. Mean forecast 61.4%, observed 63.1%. Median correct lead 23 ticks (0.36 seconds), with 211 correct calls more than 16 ticks early. Team refit 333/502 and map refit 323/490. Earlier updates sometimes replace a later kill's flag. These samples overlap.

**Spectator replay pauses**

* Vitality–MOUZ, map 2 Dust2, round 15, tick 132842. Sixteen ticks after slot 8 killed slot 4, slot 2 is the 63% pick. Slot 2 gets the return 45 ticks later.
* Vitality–Falcons, map 1 Inferno, round 19, tick 171402. At half a second after slot 5 killed slot 4, the model puts slot 2 at 81%. The return follows 31 ticks later.
* Vitality–MOUZ, map 1 Nuke, round 1, tick 2886. The update picks slot 5 at 55% after slot 2 killed slot 7. Slot 6 gets the return instead.
* Vitality–MOUZ, map 2 Dust2, round 10, tick 83614. The 61% call for slot 1 expires without a qualifying trade.

**Player review** — Hide the spectator overlay. Rewind to the player's own view before the kill feed changes. Ask “Which angle were you holding? When did you start moving, and what information did you have then?” Compare the next quarter-second with the prior one. Check visible movement, the player's own available audio and recorded calls. A model flag alone cannot establish whether a swing was available or advisable.

## Bond | Will the killer get another pick?

**Spectator rule.** After an eligible preplant kill, forecast whether the same player takes the next opposing gun kill or dies to the other side first. Require at least 40% for the chosen outcome and a lead of at least 20 percentage points over the alternative. Other players can get the next kill, and the window can close without one. Take the first qualifying forecast per round, resolving simultaneous calls by confidence.

Strict development yields 490 calls in 1,780 rounds (27.5% coverage). Mean forecast 61.3%, observed 292/490 (59.6%). The opposite outcome happens 60 times, another outcome including tied kills 51 times, and no qualifying gun death 87 times. Median lead on correct calls is 24 ticks (0.38 s), with 200 at least 16 ticks early. Teams 303/498 and maps 306/511. Without the separation rule, coverage rises to 545 rounds with 314 correct and 79 opposite outcomes. These are overlapping exploratory thresholds.

The return call hits 244/405. A repeat kill hits 48/85. Even when no rival has a clear estimated line to the killer, 52/88 calls are right. In 47 calls at least one rival has a smoke-obstructed line, with 26 correct. In 127 calls at least one rival has a positive flash field, with 76 correct. These groups overlap and the affected player need not be the next participant.

* Vitality–MOUZ, map 1 Nuke, round 8, tick 63717. Slot 1 kills slot 5. The model gives a return 55% and a repeat 13%. Slot 1 falls 17 ticks later.
* Vitality–MOUZ, map 1 Nuke, round 7, tick 48554. Slot 7 kills slot 0. Repeat 71%, return 25%. Slot 7 gets another kill 19 ticks later.
* Vitality–MOUZ, map 2 Dust2, round 5, tick 36132. Return 61%, repeat 13%. Slot 5 gets another kill after 45 ticks.
* Vitality–Falcons, map 1 Inferno, round 3, tick 27777. The 70% return call expires without a qualifying gun kill.

**Player POV.** Keep the spectator forecast hidden. Freeze on your first kill. Which sightline could you still hold with your remaining ammo? Could you break contact before resetting your aim? Check the next half-second in your own view and listen for recorded calls. The result alone cannot tell you whether continuing the fight was a good decision.

## Fork | Two losses on one side or one on each?

**Spectator replay.** Start the four-second window at an eligible opposing gun kill. Recheck at 16 and 32 ticks only if no further qualifying gun death has occurred and the board remains eligible. Stop at plant or round end. Each question uses its own first 35% call per round. Calls can overlap, so do not add their totals.

* Will there be two more ordered gun deaths? The updated model flags 1,182 of 1,780 rounds and gets 599 right. Mean forecast 51.4%, observed 50.7%. In 151 flagged rounds there is no qualifying death before cutoff. Median lead to the second death on hits is 133 ticks. In 498 hits the call precedes the first death by at least 16 ticks.
* Will the same side lose both players? 159/394 correct, mean forecast 42.7%, observed 40.4%. Median lead to the second death 113 ticks. Only 68 of the 159 hits involve the same player scoring both kills.
* Will each side lose one? 100/317 correct, mean forecast 40.9%, observed 31.5%. Only 61 of the 100 hits are exact returns on the first subsequent killer. This forecast is overconfident. Keep it as a review prompt.

**Replay examples**

* Vitality–MOUZ, map 1 Nuke, round 1, tick 2870. Sixteen ticks after slot 2 killed slot 7, both next losses fall on slot 2's team, 77 and 113 ticks after the pause. Slot 6 kills slot 2, then slot 5 kills slot 4.
* Vitality–MOUZ, map 1 Nuke, round 7, tick 48589. Slot 7 has just killed slot 4. Slot 7 kills slot 3 at tick 48605. Slot 2 kills slot 7 at tick 48752, 163 ticks after the pause.
* Vitality–MOUZ, map 2 Dust2, round 14, tick 126217. The 41% same-side call expires without another qualifying death.

**Player POV.** Rewind before the feed changed and hide the overlay. Ask “Whose angle were you covering? How far would you have to move to help? What could you check before committing?” Compare your movement with the nearest teammate's timing using only what was available in your view or comms. A two-loss prediction cannot establish blame or prescribe a swing.

### Bearing · ask about the last known line

Pause before showing the spectator overlay. Ask “Which angle did you last clear, how long ago, and which exit could your teammate cover?” Show only the player's own confirmed evidence in their view. Never put a hidden opponent on screen or assume a teammate called.

For review only, take the first own-history prediction of at least 35% per eligible round. Strict development caught a gun damage exchange on 241 of 540 calls across 824 eligible rounds, with 299 false alarms. The mean forecast was 44.7% against 44.6% observed. Median hit lead was 58 ticks (0.91 s), with 171 hits at least half a second early. Team and map refits hit 256/552 and 255/563. Raising the threshold to 55% left 51/86. Sparse sampling and spectator selection rule out live recommendations.

Spectator review examples on Vitality–MOUZ Nuke map 1, using demo slots. Round 2 tick 5608, slot 8 vs 4 scored 41.5% after a sample four ticks earlier and exchanged damage 85 ticks later. Round 5 tick 32293, slot 1 vs 9 scored 41.3% after 121 ticks and exchanged damage 48 ticks later. Contrast round 3 tick 16463, slot 3 vs 9 at 49.5% after 68 ticks with no exchange by cutoff.

### Glance · how much warning did the replay actually give?

At the first 55% route-and-facing call per round, 686 of 899 calls hit (213 false alarms, 1,140 eligible rounds). Mean forecast 77.7%, observed 76.3%. Median hit lead was just 17 ticks and only 192 hits gave at least 32 ticks. This broader sample includes open fights. Do not compare its precision directly with Bearing's screened subset.

For a pause point, instead predict first pair damage 32 ticks or more after the feed through four seconds or earlier plant/end. A faster exchange counts as a miss. At 30%, strict development produced 153 hits from 493 calls (35.0% expected, 31.0% observed), 107 too fast and 233 without contact. Median hit lead was 73 ticks. Use these to select review clips, never as live warnings.

Spectator examples on Vitality–MOUZ Nuke map 1. Round 5 tick 32228, slots 1 and 9 scored 33.3% after an estimated personal sighting 56 ticks earlier. Contact followed 113 ticks later. Round 1 tick 3082, the same slots scored 40.7% but exchanged damage just 16 ticks later. Pause the first clip and ask which line the player had personally cleared and what cover they could reach. Keep the unseen rival, predicted direction and spectator cue stream off the player's display.

### Purse · separate danger calls from objective calls

Spectator review only. First 45% alert per round for a specific player dying in the next two opposing gun kills inside four seconds or earlier plant/end. Strict development saw 737 hits in 1,239 calls across 1,780 eligible rounds, 502 false alarms. Expected 63.7%, observed 59.5%. Median lead 50 ticks, with 494 hits at least half a second early. Screened players drove much of the optimism (58.9% forecast vs 52.3% observed, 641 calls). Carrier alerts hit 73/129. In Vitality–MOUZ Nuke round 9 at tick 72882, slot 1 scored 82.9% and died 54 ticks later. Compare round 3 tick 16463, slot 3 at 51.7% with no qualifying loss.

First 50% eight-second plant call per round hit 252/360 with 108 misses (75.7% expected vs 70% observed), median lead 267.5 ticks and 217 hits at least a second early. Team and map refits hit 257/354 and 262/362. Nuke round 9 tick 72686 scored 72.1% and the plant followed 411 ticks later. Vitality–MOUZ Dust2 round 18 tick 159685 scored 67.4% but the plant came 20 ticks beyond the deadline. Pause before revealing the outcome. Ask attackers what cover they can offer the carrier from their current angle. Keep hidden defenders and inferred C4 positions out of player advice.

### Escort · review the carrier's fallback

First 35% fatal release call per round hit 240/532 across 1,698 eligible rounds, 292 misses. Strict development expected 53.5%, observed 45.1%. Median lead 86 ticks, 197 hits at least half a second early. In Vitality–MOUZ Nuke round 1 tick 2947, slot 4 lost the C4 36 ticks later with quick recovery. Round 7 tick 48554, slot 3 lost it 51 ticks later without quick recovery. Round 10 tick 82378, slot 0 scored 55% but no qualifying loss occurred. Pause before the outcome and ask which teammate could safely retrieve the C4 from that position. Show only confirmed team information.

For unresolved drops, first 50% individual pickup calls from the independent player model hit 160/286 across 986 rounds. Forecast 64%, observed 55.9%. Of 126 misses, 19 had another collector within five seconds. Median hit lead 99.5 ticks and 128 hits had at least 32 ticks. Simply choosing the nearest by estimated route hit 159 on those same calls. Use as a spectator clip filter only.

### Pinch · replay a duel before revealing the trade

At the first 35% exact attacker–victim call per round, the board-context model hit 503/980 across 1,780 eligible rounds. That leaves 477 misses. Expected 49.8%, observed 51.3%, median lead 27 ticks and 213 hits at least half a second ahead. A 12% rapid trade flag hit 50/336 (13.8% forecast, 14.9% observed). Requiring the exact first duel plus a quick return at 8% yielded just 14/109. Keep this spectator-only.

For more time to pause, the two-seed local model subtracts probability of the first kill by tick 32 from each next-kill probability using its kill timing head. At 25%, strict development hit 221/777 (31.8% expected, 28.4% observed), median lead 71 ticks. Of 556 misses, 158 had an earlier qualifying gun death. Teams hit 216/770 and maps 231/764.

Spectator examples on Vitality–MOUZ Nuke. In round 3 at tick 16950 the model assigned 34.0% to slot 9 eliminating slot 3 after the half-second cutoff. It happened 99 ticks later. Round 4 tick 20711 scored 43.7% for 9 against 0 but no qualifying kill followed. Ask the player which teammate could cover their next peek from confirmed positions. Keep opponent identities, hidden angles and the forecast off the player view.

### Riposte · pause before the next duel

Spectator only. Half a second after a feed kill with rosters unchanged, the first 50% exact duel call hit 307/480 in 1,779 eligible rounds. Expected 62.7%, observed 64.0%, 173 false alarms. Median lead was only 18 ticks. Only 82 hits gave more than half a second.

For a longer pause, require the next duel more than 32 ticks after the update. At 25%, 143/489 hit, 346 missed including 111 earlier events. Mean forecast 31.1% vs 29.2% observed, median hit lead 64 ticks. Teams hit 139/469 and maps 129/432. On Vitality–MOUZ Nuke round 3 tick 16982, slots 9 against 3 scored 30.1% and the duel followed 67 ticks later. Round 4 tick 20743, slots 9 against 0 scored 26.6% but no qualifying kill followed. Ask what line the player personally cleared after the feed. Hide inferred rival positions, identities and unseen turns.

### Iris | Review the first exposed angle

Offline development review only. Use the personal vision model at +32 ticks, first qualifying board per round and highest qualifying risk on that board. The death horizon has at most 3.5 seconds left. At .35 the model flagged 971 of 1,779 rounds with 546 deaths and 425 false alarms. Mean forecast .546 versus observed .562. Median hit lead was 30 ticks and only 257 hits gave more than half a second. At .50 there were 422 hits and 209 false alarms, .648 predicted versus .669 observed and 21.5 ticks median lead.

Predicting deaths more than 32 ticks away at .20 gave 316 hits in 1,219 flags, including 903 misses counting earlier deaths. Median hit lead rose to 98.5 ticks (1.54 seconds), with .278 predicted versus .259 observed. Too noisy for live warnings.

Vitality–MOUZ Nuke review points at the .35 setting

- Round 2 tick 9388, slot 7, .407 risk, death 137 ticks later.
- Round 3 tick 16119, slot 1, .494 risk, death 73 ticks later.
- Round 1 tick 2886, slot 5, .599 risk, no qualifying death. Review this miss alongside the hits.

Freeze the player's view. Which angle could you cover from here? Could a visible teammate trade if you swung? Check the next second before proposing a change. Keep hidden positions, emission weights and other players' sightlines out of player advice. A ray is an opportunity to see. It cannot establish awareness.

### Garnet | Two-sided losses and the player who just scored a kill

Spectator replay bookmarks only. First qualifying prediction per round among 1,779 development rounds, at +32 ticks. The two-sided forecast uses fused counts. The feed killer forecast uses single and double identity assignment. Neither identifies an actual trade by itself.

| Review target | Flags | Hits | False alarms | Mean forecast | Observed | Median hit lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both sides lose someone, .25 | 453 | 166 | 287 | .315 | .366 | 100 ticks to second side |
| Feed killer dies, .25 | 1,112 | 562 | 550 | .434 | .505 | 58.5 ticks |
| Feed killer dies, .50 | 463 | 335 | 128 | .643 | .724 | 29 ticks |

At .25 the two-sided alert led the first death by only 26 ticks on median hits. Only 63 hits led it by more than half a second. Selected forecasts understate observed rates. Avoid live alerts.

In Vitality–MOUZ Nuke round 1 tick 2886, the .366 two-sided forecast preceded losses at +61 and +196 ticks. The earlier Iris slot-5 warning missed at this same board. A useful spectator forecast can still single out the wrong person. Round 9 tick 72036 had .263 risk with a loss at +25 and no opposite loss in the window. Round 4 tick 20743 had a .626 feed killer forecast with no further death.

Review from each player's own camera before showing the spectator timeline. Was a teammate visible and in position to assist? How long would it take to regain cover after firing? Verify damage and kill order before describing a trade. Never supply hidden opponents, inferred callouts or model-only bearings as player advice.

### Opal | Bookmark a potential opening duel

Use the joint forward projection model for offline spectator review only. A projected opening is a currently blocked directed ray that clears in at least one extrapolation. The outcome is a matching next gun kill. An alert can be right about the matchup even if it predicts the wrong route.

First qualifying alert per round across 1,779 development rounds

| Target | Flags | Hits | False alarms | Mean probability | Observed | Median lead to kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any projected opening pair at .50 | 339 | 252 | 87 | .674 | .743 | 42.5 ticks |
| Highest ranked opening pair at .20 | 513 | 206 | 307 | .373 | .402 | 46 ticks |
| Highest ranked opening pair at .30 | 348 | 156 | 192 | .447 | .448 | 45.5 ticks |

At .50 the broad alert covered 19% of rounds. Only 161 hits led the kill by more than half a second. The exact .30 alert had 100 such hits. Lead to first visual contact may be much shorter.

Vitality–MOUZ Nuke spectator bookmarks at the exact .20 threshold

- Round 3 tick 16982, slots 9 to 3 at .474, matched 67 ticks later.
- Round 6 tick 44921, slots 6 to 2 at .223, matched 112 ticks later.
- Round 11 tick 88933, slots 2 to 5 at .448, a different pair scored after 13 ticks.

Begin with the player's camera and hide the observer overlay. Which angle does continuing this strafe expose? Could a visible teammate cover it? Then compare the actual route and timing with the spectator projection. Do not disclose an unseen opponent or infer that the player saw or heard them.

### Beryl | Review the gap between opening and return

Offline spectator bookmarks only. Take the first qualifying alert in each of 1,779 development rounds. Use the field mixture and average projected and reverse-edge ranks. Impossible trades count as no return.

| Prediction | Flags | Hits | False alarms | Expected | Observed | Median ticks to first kill / reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any rapid trade at .12 | 489 | 92 | 397 | .180 | .188 | 27 / 75.5 |
| Named trader at .08 | 222 | 24 | 198 | .122 | .108 | 16 / 43.5 |
| Exact three-player chain at .08 | 191 | 25 | 166 | .125 | .131 | 17 / 45 |

Only four exact hits led the opening by more than 32 ticks. The forecasts can be reasonably calibrated while still being poor live warnings.

- Vitality–Falcons Anubis round 11 tick 93786. The .177 chain matched when slot 7 killed slot 3 after 13 ticks and slot 1 returned the kill after 45 ticks from observation.
- Vitality–MOUZ Nuke round 2 tick 9388. The .156 forecast had the right opening pair, slots 7 and 3. The killer died 125 ticks after that opening, outside the rapid window. Review this as a timing miss.

Replay both perspectives independently. When did the teammate first have a clear angle? Did the original swing leave enough time to assist? Check the actual footage before inferring intention. Keep projected opponents, hidden angles and inferred sound knowledge out of player-facing advice.

### Zircon | Bookmark the follow-up fight

Spectator replay only. The first qualifying alert per round gives the following development results across 1,779 rounds. Exact chains require both shooter-victim pairs in order, regardless of the gap between kills within the window.

| Target | Flags | Hits | False alarms | Expected | Observed | Median ticks to first / second kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any ordered second duel at .50 | 499 | 352 | 147 | .657 | .705 | 26 / 93.5 |
| Exact second pair at .12 | 455 | 91 | 364 | .189 | .200 | 17 / 71 |
| Both exact pairs at .08 | 567 | 89 | 478 | .144 | .157 | 18 / 84 |

Only 27 of the 89 exact-chain hits preceded the first kill by more than half a second. In 232 of the 478 misses another chain occurred. Prefer broad review bookmarks over live identity calls.

- MOUZ–Falcons Dust2 round 2 tick 8364. At .211, slot 9 eliminated 2 after 65 ticks and slot 1 returned the kill after 135 ticks from the bookmark.
- Vitality–MOUZ Nuke round 2 tick 9388. The .353 chain matched slots 7 to 3 and 4 to 7. The 125-tick gap explains why this correct sequence was a miss for the rapid-trade forecast.
- Vitality–MOUZ Nuke round 11 tick 88933. The .105 forecast had the first duel right but predicted slot 9 returning against 2. Slot 0 instead eliminated 5.

Pause before the opening fight and check each player's visible route and crosshair placement. Replay the gap before judging whether a return was available. Keep the observer forecast, hidden opponents and inferred intent out of player advice.

### Jasper | Plant window or elimination?

At the feed, the C4 was held outside a site zone and unequipped on 5,088 boards in 1,657 rounds. Review the first .50 forecast per round from the model without movement. The 16-second plant alert flagged 639 rounds with 448 hits and 191 false alarms. Mean forecast .726, observed .701. Median hit lead was 9.55 seconds. In 63 misses the plant happened later. The eight-second alert hit 115 of 197 with 5.84 seconds median lead, .659 forecast and .584 observed.

Vitality–MOUZ Nuke spectator review points

- Round 7 tick 52064, .602 forecast, plant 14 seconds later and T win.
- Round 17 tick 152668, .744 forecast, plant 12.67 seconds later and T loss.
- Round 19 tick 169235, .876 forecast, no plant and T win.

Freeze the carrier's camera. Which route fits the displayed clock? Which teammate can cover the crossing from a position the player knows about? Check the replay before judging the answer. Spectator estimates of defender travel, hidden positions and previous carrier assignments must stay out of player advice.

## Coral — look past the nearest site

Spectator replay only. Freeze on the first eligible gun-kill update where the model favors the farther site with at least .65 probability **given a plant**. Require a feed carrier outside the recorded plant zone with C4 unequipped. On strict development this flags 137 of 1,779 rounds. Only 58 produce a plant. Of those, 45 land at the farther site (77.6%, series bootstrap 66.1–88.2%). Median time to plant among the 58 is 34.35 seconds. The unconditional hit rate is 32.8% against 25.4% predicted. Use this for replay selection. Calling a committed rotation here would overstate the evidence.

- Nuke round 9 tick 72036. Estimated routes about 2,387 and 2,831 units. Conditional forecast .818 for the longer route, eventual plant there 16.58 seconds later.
- Nuke round 14 tick 124951. Conditional forecast .779 for the longer route. They planted at the nearer site 49.64 seconds later. A long window gives teams time to change plans.

For a time-specific bookmark, multiply the estimated probability of planting within 16 seconds by the higher conditional site probability. This approximates short-horizon choice with eventual choice. First early read above or equal to .50 covers 621 rounds (34.9%), with 441 on-time correct sites, 180 misses on timing or absence of plant and zero opposite-site plants within the window. Mean forecast 71.7%, observed 71.0%, median successful lead 9.47 seconds. Nuke round 7 tick 52064 hits after 14 seconds. Round 16 tick 143215 misses despite correctly favoring the eventual site, because the plant takes 34.73 seconds.

For player review, use the carrier's own camera and known teammates. Ask who can clear the next angle, who can trade that player, and how much time a route change would consume. Keep defender positions, inferred destination and spectator probabilities out of player advice.

## Marble — which defender is already turning toward the other site?

Spectator replay only. Pause half a second after a qualifying opening gun kill. Pick the defender with the highest modeled chance of surviving and making substantial progress toward their farther site. A flag requires .65 or more. The forecast looks 4.5 seconds ahead to the sampled position. It cannot date the decision to move.

- Strict development gives 482 flags in 1,549 rounds (31.1%). Of those, 384 meet the movement threshold and 98 miss. Mean forecast 83.2% versus 79.7% observed. Only 33.0% satisfy the stricter rule of making the farther site the nearer one as well. Avoid announcing a site switch on this cue.
- For the shorter 1.5-second lookahead, 257 of 302 qualify. Mean forecast 83.1%, observed 85.1%, coverage 19.5%. These calls favor movement already underway.
- Nuke round 2 tick 14774, defender slot 5 on the zero-based ten-player board. A .711 flag precedes both substantial movement and a change in nearest site at five seconds. The defender survives that interval but loses the round.
- Nuke round 9 tick 70738, slot 8. A .659 flag misses despite survival. Initial distances differ by only about 89 units. Check the camera for a short reposition before inferring commitment.

For coaching, replay only the selected player's camera and available team information. Ask which angle they must give up to move, who can cover it, and which cue would make them turn back. The forecast combines both teams' state. Keep hidden opponents and model-derived movement calls out of player-facing advice.

## Onyx — a replay question about backup

Pause half a second after the opening kill and mark the sampled point in front of a player. Ask who else could watch it if that player turns away. Advance 1.5 seconds and check each camera. For spectator commentary use the observed replacement only after checking the replay.

In strict development, requiring the top candidate to hold at least 70% of summed candidate scores and a joint forecast of .10 gives 880 calls across 1,549 rounds. Of 196 observed transfers on those points, the predicted name matches 186. The other 684 calls have no transfer at all. Overall precision is 21.1% versus 19.9% predicted. Candidate share is a ranking aid, not the probability of a transfer.

With no initial support the same filter gives 215 calls, 33 hits, three wrong names and 179 missing events. Two examples use zero-based slots.

- Nuke round 10 tick 80667. Slot 0 covers slot 4's point at the later snapshot. Joint forecast .174 despite an 86% candidate share.
- Nuke round 12 tick 94173. Same slot pairing, .101 joint forecast and 74% share. No replacement occurs.

For player coaching stay with the player's view and known teammate information. Ask what would confirm that someone else has the angle before turning. A teammate facing the right direction in spectator footage does not prove they called it or saw a threat.

## Agate — will anyone still have this angle in half a second?

Spectator replay. Pause 32 ticks after the opening kill. Mark the modeled point in front of the observer with the highest team vacancy forecast. Check the next 32 ticks from multiple cameras. A point with no estimated coverage may still be safe, irrelevant or deliberately conceded.

- A .70 cutoff gives 159 calls across 1,549 openings, 10.3% coverage. Mean forecast 76.4%, observed 124/159 (78.0%), 35 false alarms. Held-team and map refits give 80.1% and 80.5% on their selected calls.
- Nuke round 7 tick 53458, slot 5. Forecast .827. The observer is gone by the checkpoint and nobody on their team covers the sample. Avoid attributing it to a deliberate turn.
- Nuke round 6 tick 44421, slot 2. Forecast .742. The original observer loses the ray but a teammate covers the point. This is a useful false alarm to review from both cameras.

Predicting a specific replacement remains harder. At .30 joint probability, the best named pair per opening gives 94 hits in 255 calls, mean forecast 41.7% and observed 36.9%. In 222 calls someone already had backup coverage. Do not announce an intentional rotation. For player review use only their own information and ask which angle they can still see after moving, and what confirmation they have from a teammate.

## Azurite — review a possible peek before calling it

Spectator only. Pause 32 ticks after the opening kill. Among opposing pairs where the potential shooter lacks an estimated screen view of the target, choose the highest predicted chance of a gun kill against that specific player within two seconds. A miss includes cases where a different pair fights. A shot can land before the next sampled visibility check.

At .30 or higher on strict development, 139 of 1,549 rounds get a bookmark (9.0%). Mean forecast 43.1%, observed 58 hits (41.7%) and 81 false alarms. Ten successful shooters are killed by the other team within two seconds of the predicted kill. Median lead on hits is 0.39 seconds. That is useful for replay scrubbing. It leaves little time for live instruction.

- Nuke round 2 tick 14774. Slot 4 against slot 8 scores .353. The kill arrives 26 ticks later without a rapid return kill. By the half-second sight checkpoint the fight is already over.
- Nuke round 7 tick 53458. Slot 4 against slot 5 scores .405. That particular gun kill never arrives in the forecast window. Losing a sampled angle alone cannot tell us which shooter will capitalize.

For a player-facing review, freeze the camera before the movement. Ask which angle opens first and whether a teammate could trade from their last known position. Do not reveal the target, opponent timing or projected sightline from spectator data.

### Lapis · When a visible opportunity doesn't convert

Spectator review only. Take one projected pair per opening without estimated attacker sight at +32. At a .30 threshold for a kill by +160 without an opposing gun kill of the attacker in the following two seconds, 82 of 1,549 strict openings triggered (5.3%). Mean predicted probability was 40.6%, 37 landed, 45 missed. Median lead to the kill on hits was 406 ms. Team and map refits landed 33 of 81 and 33 of 75. These are replay bookmarks. The time budget and false alarms rule out a live warning.

In development opening index 298, the forecast was 38%. Six consecutive samples from +40 to +80 had an estimated sight line. Damage followed at +84 without a kill by +160. In opening 20 the forecast was 52% and the kill arrived at +38, just 94 ms after the read, with no intervening sample. Avoid narrating either as proof of awareness or reflex speed.

For a player reviewing their own POV, ask “Pause on your first clear frame. Where was your crosshair, and could a teammate follow your swing?” Leave hidden positions and model probabilities out of that conversation.

A separate offline budget test ranked the top 100 openings from the second seed without cue history. In strict folds motion projection gave 37 correct calls versus 34 static. Only 11 versus 7 gave at least half a second of lead. The half-second count was 16 versus 7 on team refits and 14 versus 6 on maps. The strict interval includes zero. Intervals condition on the selected list, with no reranking inside resamples. A fixed review budget depends on the entire replay collection.

### Kyanite · How early is early?

The simple event model picked one next pair at +32. At .30 it flagged 310 of 1,549 openings (20%), averaged 47.9% confidence and got 158 correct with 152 false alarms. Median lead was 320 ms to the kill but only 156 ms to first post-read damage between those players. Just 17 calls landed at least half a second before that damage. Earlier exchanges may already have occurred.

In spectator replay 235, the pair lacked estimated sight at +32. The 55% call preceded the kill by 938 ms but the attacker dealt damage just 31 ms after the read. Replay 36 had a 41% call and no qualifying kill. Avoid claiming the player anticipated a peek. For POV review ask “At the first damage frame, were you already committed to the fight? Where could you break contact?”

Training explicitly for at least half a second before post-read damage improved the top 100 review slots from 3 to 16 correct strict, 5 to 17 on team refits and 2 to 15 on maps versus ranking the same network by any next kill. Strict mean probability was 19.5%, with 84 misses. At a quarter second the strict count rose from 11 to 28. These are exploratory fixed-budget replay results without reranking uncertainty. Keep them spectator-only.

### Euclase · What qualifies as an early replay bookmark?

Resampling 61 series 3,000 times and reranking fixed forecasts each time, Kyanite's strict top 100 gain was 13 picks (95% interval about 5 to 19) with half a second before post-read pair damage. The interval conditions on trained forecasts. Removing 1,222 directed rows with gun damage between the pair through +32 leaves 266 eligible next kills. Also excluding any sampled sight in either direction from −16 through +56 leaves 199.5 after half weight for simultaneous first kills. The sight proxy can miss brief contacts.

On that stricter target, the top 100 attacker bookmarks covered 6.5% of openings. Strict forecasts averaged 18.4%, with 20 correct, 80 misses, three return kills and median lead 875 ms to the first sampled sight or damage on hits. Team and map refits got 16 and 15 correct. Ranking by any next kill got 10, 9 and 9. Naming the exact pair reduced strict hits to 12. Keep these as spectator search results.

Opening 388 had first sampled sight at +136, damage at +138 and a kill at +144 followed by a trade. In 945 the predicted attacker got the next kill, but damage at +51 left only 297 ms of warning. Count it as a miss. For player review ask “When the opening kill came in, what made you turn, and who was covering the angle you left?” Never infer that a player heard a particular shot from the demo alone.

### Hambergite · Review the attempted trade

For spectators, select one of the four surviving teammates half a second after the opening death. At .30 probability of killing the opener by the two-second mark, competition flagged 144 of 1,549 rounds (9.3%). It averaged 49.7% confidence and got 65 correct with 79 false alarms. Of those 65, 49 avoided a subsequent opposing gun kill within two seconds or by round end. Team and map refits got 58 of 139 and 59 of 138. Strict median lead to the return kill was 344 ms but only 156 ms to first post-read damage between the pair. Only eight hits gave half a second before that damage.

In opening 30, the 45% pick dealt or received damage six ticks after the forecast. The trade landed at +60, and the responder was killed in return. In opening 12 a similar 43% pick exchanged damage at +59 without killing the opener by +160. A short trade chain can consume the apparent advantage.

For a player's own review, pause when the teammate dies. Ask “What did you know about the fight, and which angle did you leave when you turned?” Use the player's footage and available calls to answer. Keep the exact shooter bearing, spectator probabilities and hidden positions out of player advice.

### Kornerupine · An angle can be covered after the opponent leaves

Spectator review, one newly covering teammate per opening at most. With a .30 threshold the strict location forecast flagged 192 of 1,549 openings (12.4%). It averaged 54.0% confidence and landed 87 times with 105 false alarms. Median lead on hits was half a second. Only 48 of those 87 had estimated sight of the opponent on the first frame covering the original location. Team and map refits landed 94 of 192 and 98 of 208. Explicit replacement of a teammate's lost coverage yielded just six hits from 12 calls.

In development opening 24, the selected player covered the old position at +64 and first had estimated sight of the opponent at +80, a quarter second later. In opening 11, an 89% location forecast missed entirely despite estimated sight of the opponent from +64 through +80 and a return kill. Replay commentary should distinguish those two events. For a player reviewing their own footage ask “When you picked up that angle, what was the last position you could verify? Who had the exit?” Keep hidden movements out of the prompt.

### Axinite · A broken sight line is a poor cue to call a safe exit

Spectator bookmarks only. Take the first forecast at or above .30 per loss episode. For the observer dealing gun damage to the same rival within half a second, 121 of 623 episodes triggered (19.4%). Average forecast was 43.8%, with 40 hits and 81 false alarms. Median lead on hits was 180 ms and only 14 gave at least 250 ms. Team and map refits hit 42 of 119 and 40 of 109. For next-frame sight alone the strict model landed 13 of 38 alerts. Episodes can overlap.

In episode 14, sight returned two samples after the alert and damage followed one sample later. In episode 20 a kill followed five ticks after the alert without another sampled sighting. A demo sampled every eight ticks can miss the decisive frame. Avoid inferring a blind shot. For player review ask “Where did you last see movement, and what part of the exit did you check before moving your aim?” Keep projected hidden positions and spectator health information out of advice.

### Phenakite · flag fights for replay review

Use the first half-second death estimate above or equal to 30% for any live player, choosing the highest at that clock. In strict development this flags 361 of 1,548 openings (23%). Mean forecast 48.5%, observed 52.1%, median lead on 188 hits **203 ms**. With a 40% cut, coverage drops to 17%, precision rises to 61% and lead falls to 188 ms. These are retrospective windows requiring a full half-second before plant or round end.

**Spectator.** At 30%, 312 of 361 players lost HP or dealt gun damage. Of 173 false death alerts, 51 players actually got a gun kill in that window and 13 of those died to enemy gunfire within two seconds of their kill. In one replay the flagged player had 72% predicted risk, got the kill, and died 49 ticks after the alert, outside the 32-tick horizon. In another, the player had 62% risk, got the kill and survived the reply window. Review the attempted trade before calling an exposed player doomed.

**Player review.** Rewind before the contact and ask “When you fired, which teammate could follow your peek? What cover could you reach if they couldn't?” Use only the player's own view and known teammate information. Never surface these spectator probabilities or infer that a player heard a step. The lead is far too short for live instruction.

### Spodumene · a replay bookmark with very little warning

**Spectator review.** Pick the highest actor forecast at the first half-second clock reaching 75% contact probability. Averaging the two trees and two softmax models flagged 484 of 1,548 openings (31%). Mean forecast 86.8%, observed 86.4%, 66 false alarms. Of 418 hits, 85 got a gun kill without a quick return, 40 got a kill and were traded, 165 died without a kill and 128 exchanged damage without dying or getting a kill. Median lead was only 94 ms. Only 65 hits had at least 250 ms of lead. Two of 54,466 actor labels differed from the event-time check, neither affecting hit timing at this cut.

One actor with 67% forecast probability of dying without a kill instead got a kill and was traded. Another with 47% had no qualifying event for 58 ticks. Use this to locate contested moments, then rewind to the setup.

**Earlier warning.** Forecasting first contact specifically in the second half of the next second gave 97 hits from 602 flags at a 15% cut. The 505 timing misses include 158 early contacts. Mean forecast 21.7%, observed 16.1%, median lead on hits 719 ms. That error rate rules out live prompts.

**Player review.** Replay from the player's camera and pause before the swing. Ask “If you get the first kill, can you break line of sight before the reply? Which teammate can cover your exit?” Keep unseen opponent bearings and all spectator risk estimates out of advice.

### Euclase paths · flag a specific duel before the players see each other

**Spectator only.** For each opening, take the first clock with an opposing pair above the cut, breaking ties by highest risk. Neither player has estimated sight of the other at that instant. They may have seen each other earlier. Count a hit only when that pair exchanges enemy gun damage or a gun kill in the next second. Across 1,548 development openings the 40% cut flagged 415 (26.8%), with 258 hits and 157 false alarms. Mean probability 60.4%, observed 62.2%, median lead 375 ms. At 60%, precision rose to 79.1% but coverage fell to 14.5% and lead to 297 ms.

A pair flagged at 78% produced a gun hit 49 ticks later and a kill without a quick return. Another flagged at 43% took 268 ticks to exchange gun damage, over four times the horizon. The second is a false alarm. Inspect the route change or delay on replay before explaining it.

A separate actor model averages the raw and clearance projections. With neither incoming nor outgoing estimated enemy sight, a 15% threshold for first contact specifically in the second half of the next second yielded 619 flags. Of these, 168 were on time, 133 early and 318 had no qualifying event. Mean prediction 25.5%, observed 27.1%, median lead on hits 719 ms. Use for replay search only.

**Player review.** Rewind to the player's view before the swing. Ask “What angle were you clearing as you moved? Could your teammate see that angle when you stepped out?” Show only information available to the player. A projected crossing is no evidence of hearing an enemy.

### Euclase cover · review the opportunity to trade

**Spectator replay.** After each of 760 gun deaths, select the teammate with highest predicted chance to kill the shooter within two seconds. At a 30% cut this produced 91 flags (12% coverage), 36 exact returns and 55 false alarms. Median time to a correct return was 578 ms. The model was overconfident, averaging 52.4% against 39.6% observed. Shrinking probabilities a quarter of the way toward 5% gave 40.5% on the same flags. That correction was tried after seeing the errors and remains unverified.

In one flagged clip, the responder hit the shooter eight ticks after the death and finished the trade at tick 27. Another flagged player landed damage at tick 23 without securing a return. Across all 91 flags, 51 selected players dealt gun damage to the shooter. Check what interrupted the follow-up before calling it a missed trade.

**Player review.** Pause before the first player commits. Ask “Could you cover the same angle when your teammate swung? If you needed another step, when could you have called for a delay?” Use the player's view and team information. Avoid exposing the predicted responder, shooter location or unseen opponents.

### Euclase joint · when a local numbers advantage lasts

**Spectator replay.** Flag the first clock when a team without a numerical lead near a site reaches a 40% chance of leading one second later. Choose the highest qualifying side and site at that clock. In 1,548 development openings this gave 274 flags (17.7% coverage), 172 hits and 102 false alarms. Mean forecast 58.6%, observed 62.8%. Median time to the first sampled lead on hits was 375 ms. Of the hits, 139 occurred without a death and 152 held through the final three 125 ms samples.

Thirty misses briefly had a lead. In one 93% forecast, a one-on-one approach became two-on-one after 125 ms, then returned to a tie before the one-second endpoint. A 67% forecast went from zero nearby players on either side to one against zero after half a second and held. Use the count to find clips, then check actual lines, timing and utility. Distance alone cannot tell whether both players could fight together.

**Player review.** Pause as the second teammate arrives. Ask “Were you close enough to trade before the first player crossed? When one of you turned away, who still held the angle?” Keep opponent counts, paths and projected sightlines out of player-facing advice unless already known to the player.

### Euclase duel · distinguish a clean exit from a trade

**Spectator replay.** Pick the most likely opposing pair by contact probability. At the first 50% forecast for one specific player dying and the other surviving the next second, 240 of 1,548 openings were flagged. Mean forecast 63.7%, observed 60.4%, 145 hits and 95 misses. Of those misses, 41 had no casualty in the pair, 41 lost the opposite player and 13 lost both. Median lead on hits was 281 ms. The selected rival need not be the killer.

One 86% forecast went wrong when the expected survivor died at tick 21 and the other player was traded at tick 49. Review how the third player arrived. Naming the full kill and return sequence ahead of time was unreliable, with nine exact hits in 128 flags at a 2.5% cut.

**Player review.** Rewind before the first shot. Ask “After you took the fight, which angle could you leave immediately? When did your teammate have a line to follow up?” Show only the player's own view and available calls. Demo events alone cannot establish perception.

### Euclase exit — did the angle actually close?

Only 23 of 946 kill reads ending alive outside estimated enemy views began with an observer who was still alive at the end. In 660 cases nobody had estimated sight initially, in 261 only eventual victims did, and in two all other initial observers died. Avoid crediting evasive movement from the endpoint alone. Even a blocked line may reflect someone else's movement or smoke.

**Spectator replay only.** First blended alert per opening at 30% for a currently exposed player to kill and finish alive outside estimated sight yields 179 alerts (11.6% coverage), 79 hits vs 40.1% mean forecast, 100 false alarms and just 11 hits over half a second before the kill. A separate 5% kill-then-damage flag within the original second gets 29/251 (11.6% forecast, 222 false alarms). Median lead to damage is .53 s. One player got the kill at tick 48 and took damage seven ticks later. Another got the kill at tick 20 and took no further gun damage in the window despite a 21% forecast. Keep these as review filters.

**Player review.** “Pause as you finish the duel. Where was your nearest cover, and what could you confirm from your own view or calls before taking another fight?” Keep rival rankings off the player display. Demo cues cannot establish what someone heard or noticed.

### Euclase chain — why the second player matters

**Spectator replay.** First 10% joint alert per round using the victim mixture. For kill then gun death within two seconds, 254 alerts cover 16.4% of 1,548 rounds. There were 49 hits (19.3% vs 17.6% forecast), 205 false alarms, including 150 with no initial kill. Median leads were 0.33 s to the kill and 1.23 s to the return. Only 32 hits also named the correct responder. For kill then damage within one second, 53 of 299 alerts hit (17.7% vs 19.9% forecast), with 246 false alarms and median 0.89 s to damage. These are replay search filters.

One actor killed 48 ticks after the read and died at tick 95. The forecast named the responder. In another sequence the kill came at tick 60 and the death at 87, but the top responder was wrong. A 44.7% prediction got the kill four ticks later and no qualifying return death. Use the recorded sequence to narrate the outcome.

**Player review.** “Rewind to your first shot. What did you know about a second fight? Could you reach cover or wait for a teammate before re-peeking?” Show the player's own view and confirmed communications only. Demo sound events and camera estimates cannot establish perception or the effect of a different decision.

### Euclase balance — a forecast of damage can miss a clean kill

**Spectator replay only.** Use the first player per round with at least 30 HP of expected loss over one second from the .25 model. Select the largest expectation at the first qualifying clock. On strict development reads this covers 500 of 1,548 rounds (32.3%). Mean forecast 46.0 HP, observed 51.0. The 30 HP threshold was reached on 294 alerts, leaving 206 false alarms including 149 with no loss. Median first recorded crossing was 375 ms and 84 hits crossed after 500 ms. Sampling every 125 ms rounds lead up. The reconciled forecast fired 511 times with 298 hits and 213 false alarms. A more accurate overall forecast need not make a better alert.

One player projected to lose 36 HP lost 11 by 250 ms, scored a kill during the window and was dead by 875 ms after losing 43 HP total. Another projected to lose 55 HP killed an opponent and took zero damage. Never narrate the forecast as inevitable.

**Player review.** “At the first damage cue, what cover could you reach? Did your teammate have time to follow your peek?” Only use player-visible events and corroborated calls. Enemy rankings, camera projections and global demo cues stay in spectator analysis.

### Euclase fire — rewind before interpreting a turn

**Spectator replay.** First hybrid forecast of at least 30 HP loss among players who fired in the previous half second. Strict coverage 319/1,548 rounds (20.6%), 184 hits and 135 false alarms including 99 with no damage. Predicted mean loss 47.1 HP vs 48.1 observed. Median sampled crossing was 375 ms, with 35 hits beyond half a second. A player projected to lose 55 HP lost 28 by 125 ms and 55 by 250 ms, killed a rival and was traded. Another projected at 58 HP scored a kill unhurt.

**Player review.** “Was your crosshair already moving before that shot? What made you commit to the angle?” Replay the player's own view and verified audio or calls. Avoid naming an unseen shooter or claiming that the shot caused a turn.

### Euclase onset — a loaded rifle can still be unavailable

**Spectator review.** Flag the first player per round with predicted one-second death risk at least 20% and either no loaded firearm or an estimated wait above 16 ticks. The combined model flagged 80 of 1,548 rounds (5.2%). It recorded 36 deaths and 44 false alerts, with 35.1% mean forecast vs 45% observed. Median sampled lead was 375 ms, an upper bound, and 11 deaths were over half a second away. Only 11 flagged players fired within one second.

A rifle user with a 35-tick delay fired at tick 35 and was dead by tick 48. Another with a 37-tick delay fired at tick 38 and survived the window. A timer by itself cannot tell us whether a peek was a mistake.

**Player review.** “When did your weapon become usable? Could you stay behind cover until then, and what did your teammate call?” Review the player's own weapon, view and confirmed information. Keep inferred opponent timers and hidden positions out of advice.

### Euclase peel — replay a possible crossfire

For spectators, select the first clock with a blended teammate-hit forecast of at least 30%, then the highest probability exposure there. This flags 200/1,548 openings. The mean forecast was 54.0%, with 111 hits and 89 false alarms. The top teammate was among the first shooters to land damage in 101 hits. Median lead was only 250 ms and just 22 hits came more than half a second later.

In one delayed-weapon example the conditional model alone gave 62%. A teammate hit 29 ticks later and the exposed player survived the second. Another 56% case took 119 ticks, a miss for this horizon. Describe the sequence without assigning intent or credit for a save.

Subtracting early from one-second probabilities to target ticks 33–64 beat halving the blended forecast (.033947 versus .035293 strict Brier), but predicting zero scored .033920. At a 20% cut only 7 of 113 alerts landed in that window, 38 came early and 68 missed completely. Suppress timed calls. For player review, ask “When you switched weapons, had a teammate confirmed they were holding your angle?” Use only a verified switch and player-accessible information. Spectator rays and weapon timers stay off the player display.

### Euclase clock — the timing trap

The balanced transfer forecast at 30% flagged 199 of 1,548 openings. Mean forecast 57.0%, observed 112 hits and 87 misses. The top teammate was among the first to land damage 104 times. Median lead was 242 ms. Only 23 hits came after half a second.

Explicitly selecting late probabilities of at least 15% gave 69 alerts averaging 18.9%. Ten landed on time, 13 came early and 46 missed. One replay had a death at tick 28 followed by teammate damage at tick 51. Describe the follow-up hit. Calling it a trade requires a kill. Another forecast missed the window with damage at tick 84.

Even on the previous 200 blended alerts, the transfer model favored late contact just nine times and only one arrived late. Use timing to find replay clips. Withhold countdowns and unseen threats from player advice. Review whether the second player had time to join before the first committed, using only recorded local cues and confirmed comms.

### Euclase cue — replay danger before visual contact

Spectator filter only. A living rival within 1,200 units produced a step message in the last half second and the player has no current estimated sight of any rival. Take the first clock with at least 20% one-second death risk, breaking ties by risk. Use the forecast without explicit cue inputs so the step selects the situation independently of that input channel.

This flagged 333/1,548 openings. Mean forecast 36.6%, observed 157 deaths (47.1%) and 176 false alarms. Median sampled death time was 500 ms, an upper bound. 74 deaths came beyond half a second. In 55 false alarms the player killed someone and survived the second. A 24% case was dead by tick 56. A 27% case secured a kill and survived. Both are useful clips for studying how the angle was taken. Neither identifies what the player heard or which rival mattered.

For the player's review, replay their own audio and view first. Ask “What was the first cue you could verify, and where was your teammate when you moved?” Keep the hidden rival and spectator risk out of player advice.

### Euclase stride — slow down the first exchange

**Spectator replay.** Look for a player with no estimated sight in either direction at the read and an angle projected to open within three quarter-second steps. At the first clock with a predicted killer–victim probability of at least 20%, choose the highest forecast in that opening. Source supervision flagged 187/1,548 rounds. Mean probability was 29.0%. The named rival killed the player in 63 cases (33.7%). Of the 124 misses, 16 involved a different cause or killer and 34 saw the player kill someone and survive. Median lead for correct calls was 563 ms and 37 exceeded half a second.

One 25% forecast led to a hit at tick 15 and the kill at tick 26. A 49% forecast had the predicted rival land damage at tick 31, but the player died without that rival scoring the kill. A caster can describe who opened the fight after checking the replay. Do not give the player a hidden location or predicted killer.

**Did stopping help?** Among the earliest moving players with current or projected access, a sharp drop from over 12.8 units to under 8 units per 125 ms preceded a shot within 250 ms in 58% of 72 openings, versus 27% of 539 continuing above 16 units. Matching on incoming and outgoing access, aim, weapon readiness, movement penalty and prior speed left 72 versus 289. With overlap weights the firing gap fell to 7.3 points [−3.9, +20.0]. Death, trade and winner differences were inconclusive. Displacement cannot identify a counter-strafe input. For player review, ask “When you slowed down, were you ready to shoot, and could your teammate follow the peek?”

### Euclase duelist — two guns on the same angle

For spectator review, cue the first actor with at least 8% forecast probability of a gun kill in one second followed by a return gun death within two seconds. The conditional forecast flagged 301/1,548 openings. It averaged 13.0% and hit 54 times (17.9%). Of 247 misses, 152 had no initial kill and 95 had no qualifying reply. Median lead to the kill on hits was 266 ms, with a further median 906 ms to the reply. Only 17 hits had over half a second of initial lead.

A 20% forecast produced a kill after 11 ticks and a reply 30 ticks later. Another at 19% produced a kill after 21 ticks but the reply came 155 ticks later, outside the window. Use replay timing to explain the difference. This forecast cannot identify the responder.

For player review, ask “When your teammate committed, could you both fire from your angles? What would have let you follow sooner?” Check the player's own view, weapon state and confirmed callouts. Avoid revealing hidden rivals or promising a win from a double peek.

### Who can answer the kill?

For spectator review, freeze on the first sampled pose at or after the kill. Check which surviving opponents are close and already aimed toward the killer. In 75 observed replies where the mesh and camera model gave nobody sight at that instant, distance plus aim picked the eventual responder in 57, versus 46 for distance alone. This comparison selects known replies. It says nothing on its own about whether anyone will answer.

For a more selective spectator cue, start after the kill. At 35% estimated reply risk the motion model flagged 77 of 552 eligible cases (14%). It averaged 53.9% and 44 replies occurred (57.1%), with 33 false alarms. It ranked the correct responder first on 33 hits. Median lead from sampled pose to reply was 719 ms on hits and 28 had over half a second.

A pre-kill replay filter for a kill followed by exposure used a 4% threshold on the joint forecast. It flagged 328 of 1,548 openings, averaged 9.4% and identified 42 cases (12.8%). In 109 misses the kill occurred without sampled exposure, in 177 there was no qualifying kill. On hits the median lead to the kill was 375 ms and only 12 had more than half a second. A 23% flag preceded an exposed kill by four ticks without a qualifying return. A 4.1% flag preceded a kill by 21 ticks with no sampled exposure, yet the reply came 28 ticks later.

For player review, use the player's own recording and confirmed calls. Ask “After the kill, which angle could you break contact with, and who was ready to cover your exit?” Keep hidden opponents and estimated aim in the spectator analysis.

### Exact kill-tick spectator cue

Start at the kill tick. Flag the first forecast of at least 50% return risk in a round, with a two-second deadline. The damage-aware model flagged 498 of 1,780 eligible rounds (28%). It averaged 67.3%, with 318 returns (63.9%) and 180 false alarms. It named the responder correctly on 262 of those 318 hits. Median lead was 438 ms, with 136 hits over half a second. Team and map refits each hit about 64%.

A 66% forecast named the eventual responder even though no surviving rival had estimated sight. The player had recently stepped and fired and was aimed about 6° off the killer. The reply arrived 54 ticks later. In another case with estimated sight, the leading candidate was within 2° and had just dealt and taken damage, yet the 60% forecast missed. Scrub through both sequences before assigning intent. The demo cannot confirm what a player heard or a team called.

For player review, start with the player's own footage. Ask “When the kill appeared in the feed, were you already aiming at the angle? Could you shoot immediately, and who could cover you?” Keep opponent state and spectator probabilities out of player advice.

### What happened to the responder?

Use one two-second clock starting at the initial gun kill. A held return means a rival killed the killer without subsequently dying to an opposing gun before the deadline. Late returns have less time to be answered. A round ending also closes the window.

For spectator replay, flag the first held-return forecast of at least 50% per round. The neural branch model flagged 321/1,780 rounds. It averaged 61.0% and hit 222 times (69.2%), naming the responder on 190 hits. Of 99 false alarms, 88 had no return and 11 had a return followed by the responder's gun death. Median lead to the return was 422 ms on hits, with 92 over half a second.

A 54% forecast picked a responder who got the return 54 ticks later and avoided an opposing gun death through tick 128. Elsewhere an 18% forecast for both deaths captured a return at tick 20 and the responder going down at tick 95. That double-death filter at 5% had 43 hits in 569 flags, far too noisy for an automatic call.

For player review, use their own POV and confirmed calls. Ask “After you got the trade, did you have time to leave the angle? Who could cover the next peek?” Never infer an audible footstep or reveal an unseen opponent from the spectator estimate.

### A player can be screened and already moving into the fight

In spectator review, pause on the kill. Compare each potential responder's present angle with where their current movement would put them in the next half second. Check the actual path before narrating a trade setup. Projected access was associated with both more returns and more deaths for the responder.

At a 50% threshold for a return within one second, the projected model flagged 266 of 1,780 rounds (14.9%). It averaged 64.7% and hit 184 times (69.2%). Of 82 misses, 26 returned later within the two-second window and 56 had no qualifying reply. Median lead on hits was 313 ms. Only 41 had more than half a second of lead.

One flag gave 60% by half a second and 74% by one second. The reply came after 17 ticks. Another gave 59% by one second and 63% by two, yet neither deadline saw a return. Use these as replay bookmarks. For player review, ask “From your own view, when did the angle open? Could you stop, fire and get back to cover?” Avoid identifying hidden opponents or assuming the player heard a step.

### Two kills after the landmark

For spectator review, pause at the initial kill and follow the next two opposing gun deaths within two seconds. If the next killer is immediately answered, replay the exchange from the responder's perspective. If the same shooter gets both kills, look for what kept the second player from trading. Check both paths through cover before describing a mistake.

At a 20% threshold the shared-intensity model flagged 599 of 1,780 rounds for at least two more deaths. Its mean forecast was 38.7% and 257 flags hit (42.9%). Of 342 misses, 79 had no further qualifying death and 263 had one. On hits the median leads to the first and second deaths were 453 ms and 1.23 s. The existing projection model was more selective, with 255 hits in 563 flags.

A 36% flag produced deaths at ticks 29 and 114, with the first shooter traded. A 50% flag produced deaths at 19 and 51 by the same shooter. A 43% flag produced just one at tick 17. Distinguishing an immediate trade in advance remains unreliable. The role model's 20% threshold found 38 trades in 148 flags (8.3% coverage), with 110 false alarms and a mean forecast of 26.1%.

For player review, use the player's own footage and verified calls. Ask “When your teammate opened the angle, which part of the fight could you cover? What changed after the first shot?” Keep hidden paths and model-inferred targets in spectator analysis.

### Euclase jasper · a hit and a trade are different outcomes

At the first 40% flag per round for the original killer dying to an opposing gun within two seconds, the model with extra shot and step timing flagged 695 of 1,780 development rounds (39%). The mean forecast was 59.3%. There were 421 hits (60.6%), with median lead 516 ms. The highest-ranked responder got 347 of those kills. Of 274 false alarms, 128 still involved gun damage to the original killer. The padded control caught 425 with 284 false alarms.

Spectator examples from that model include a 79% flag with damage after 11 ticks and the predicted responder killing at 17, a 52% flag where a different opponent killed at 91 and a 60% flag with damage at tick 9 but no qualifying return kill. These predictions include delayed deaths and do not require the next kill to be a trade.

For player review, replay only the player's own perspective and confirmed comms. Ask “After the first shot, did you still have an angle to support your teammate? When did you lose it?” Do not use the predicted responder or an inferred sound as a fact about what the player knew.

### Kyanite · check intervening kills

At the first 40% shot-history alert with no current modeled rival line to the killer, 314 of 1,780 rounds qualified. Mean forecast 52.9%, observed 163 returns (51.9%), 151 false alarms, median lead 766 ms. Of those returns 142 were next and 21 followed another gun death. A 60% flag returned at tick 54. A 59% flag returned at 87 after another death at 63. Keep this spectator-only. Ask the player what cover and verified calls they had after firing.

### Lapis · returning a kill can still leave a team ahead

At a 30% threshold for the original shooter's side gaining a positive gun-kill differential over the next two seconds, the .35 signed-loss model flagged 856 of 1,780 rounds once (48.1%). Mean forecast 43.4%, observed 370 hits (43.2%). Among 486 false alarms, 305 finished level and 181 went the other way. Median lead to the first death on hits was 688 ms.

In ten hits the original shooter also died. One 67% alert had deaths at ticks 4, 18 and 122. The original shooter died at 18 and their side still finished one ahead. A 65% alert ended level after deaths at 29 and 114. This is a spectator review cue. On the player's own recording ask “After the first kill, which teammate could cover your exit, and what did you communicate?” Keep predicted rival positions out of the advice.

### Euclase mica · can the next shooter be traded?

A spectator alert asks whether the next gun killer will die to an opposing gun on the very next qualifying death, both within two seconds. At the first 12% flag per round, the exploratory mixture flagged 378 of 1,780 rounds (21.2%). It forecast 17.7% on average. There were 67 hits, 309 false alarms and two unresolved ties. Median leads on hits were 453 ms and 1.17 s. Of the misses, 209 lacked a second death and 41 were repeat kills by the same shooter.

One 19% alert had a trade at ticks 20 and 95. A 24% alert instead had a repeat kill at ticks 36 and 62. Use these for replay selection only. From the player's own footage ask “When the shot came, did you still have a line to support your teammate? What could you verify before swinging?” Do not supply inferred positions or claim the player heard a cue.

### Euclase nacre · when to review a possible trade

At the first 12% flag for two consecutive gun deaths forming a trade, the shared sequence model flagged 261 of 1,780 development rounds (14.7%). It predicted 17.2% on average and hit 56 (21.5%). There were 203 false alarms and two unresolved ties. Of the misses, 136 lacked a second death and 29 had a repeat kill. Median leads to the two deaths on hits were 414 ms and 1.125 s. The Mica mixture caught 67 trades at the same threshold but needed 378 flags.

A 17% flag led to a trade at ticks 20 and 95. An 18% flag instead saw the same shooter kill again at ticks 36 and 62. For player review, pause at the first shot and use that player's recording and confirmed comms. Ask “Could you cover the angle before your teammate lost contact? What information did you have then?” Reserve all predicted enemy movements for spectator analysis.

## Euclase Opal — the second kill can go either way

Spectator replay only. At the first 12% ordered trade flag per round the strict split flagged 253 of 1,780 rounds (14.2%). Mean forecast 17.3%, observed hits 56 (22.1%), 195 clear misses and two ties. Of the misses, 132 lacked two qualifying kills and 27 featured the same shooter twice. Median hit lead was 0.44 seconds to the first kill and 1.09 to the trade. The continuous head flagged 198 rounds for 45 hits. These are separate heads before trajectory correction. Keep this as a review filter.

* Development row 3810 scored 16.4%. At +20 ticks the first kill landed and at +95 the shooter was traded.
* Row 3624 scored higher at 17.9%. The shooter took both kills at +36 and +62 ticks. Freeze before contact and compare how quickly the second teammate could contest from cover.

Player review question using only the player's own perspective and team information — “When your teammate stepped out, could you cover the same angle immediately, or did you still need to clear another angle?” Check the POV before drawing conclusions about sound or intent. Neither clip establishes which choice would have won.

## Euclase Pearl — separate the alert from the name

Spectator review. Taking the first 12% step-mix trade flag per round covered 254/1,780 strict development rounds (14.3%). Mean predicted risk 17.2%, observed 53 hits (20.9%), 199 clear misses and 2 ambiguous orders. Of the misses, 133 lacked a second qualifying kill and 30 were repeats by the same shooter. Median lead on hits was 0.41 s to first death and 1.09 s to second death. The separate ordered head's top responder matched 31/53 actual trades (58.5% against 59.7% mean conditional confidence). Only 31/254 flags got both event and name right.

* Development row 3810 had 17.0% trade risk. The top candidate held 92.4% of conditional responder probability and returned the kill at +95 ticks after a first death at +20.
* Row 3076 had similar risk (17.3%). A different teammate answered at +74 after the first death at +48. The top candidate had only 44.9% conditional probability.
* Row 3624 had 16.6% trade risk. The first shooter killed again 26 ticks later.

Keep names and forecasts in spectator review. For the player, rewind to their own POV and ask “When your teammate moved out, what could you cover without moving your crosshair? How long would it take to cover the other angle?” Review visible lines and available team calls. A demo step flag cannot establish what someone heard.

## Euclase Quartz — a review cue for the next two seconds

Spectator only. In strict development, the first pooled-model trade forecast ≥12% per round flagged 257 of 1,780 rounds. It averaged 17.1% predicted risk and hit 54 times (21.0%). There were 201 clear misses and two ambiguous orders. Median time to first and second deaths on hits was 0.41 and 1.13 seconds.

Requiring positive teammate response above 1e−6 at selection gave 176 rounds (9.9% coverage), 40 hits, 136 false alarms, 17.1% mean predicted vs 22.7% observed. On hits the median lead was 0.44 s to first death and 1.16 s to return. Among misses, 81 lacked two qualifying kills and 18 were repeat kills. Raising the response threshold to 0.1 yielded five hits in 22 alerts. No precision advantage there.

* Development row 3362 scored 19.6%. The shooter was traded at +122 ticks after the first death at +25.
* Row 3665 scored higher at 24.2%. A first death at +17 ticks had no qualifying second death by +128.

For a player review, stop before the first death. Ask “What angle were you covering as your teammate turned? Could you see their line from where you stood?” Check the player's view and comms if available. Do not infer an enemy location or call a missed trade from the alert.

## Euclase Ruby — flag the moment an angle opens

**Spectator replay only.** Pick the strongest forecast in each round, then take the top 100 rounds. This ranking needs the complete replay. On strict development, 58 of the 100 predicted pairs entered the exposed state, 42 did not. On 41 hits it lasted for consecutive samples. Of the 58 hits, 37 ended in a gun kill by that attacker within the two-second forecast window. Median time to first exposure was 0.125 s and to the qualifying death on those 37 clips was 0.844 s. Mean score 33.6% vs 58% observed. Use ranks, not those numbers as calibrated odds.

A chronological alternative takes the first score ≥25% per round after excluding already exposed pairs. Strict development flagged 83/1,780 rounds (4.7%), with 48 hits, 35 misses and mean score 35.3%. On team and map refits the same rule found 45/70 and 53/89 hits. The short lead makes this useful for retrospective review.

* Row 925 entered the exposed state at +8 ticks. The attacker got the kill at +35.
* Row 8533 met the criterion at +8, +16 and +24 without that kill within two seconds.
* Row 3544 was a false alarm despite a kill at +35. None of the four samples showed the specified exposure.

Start the player review before the landmark, from the player's POV. Ask “Which line were you holding when you turned? What could your teammate still cover from their position?” Check visible geometry and team calls before suggesting changes. An unseen opponent, an assumed sound or the final kill alone cannot justify blaming the turn.

## Euclase Spinel — separate a delayed opening from an immediate one

For spectator review only, take the first top-pair score ≥15% per round after calibrating on the strongest pair per training landmark. Strict development flagged 139/1,780 rounds (7.8%). Mean forecast was 23.9% and 36/139 hit (25.9%). There were 103 false alarms for the delayed target, including 34 where the angle opened at the first sample, too early to qualify. Median lead was 0.25 s to the opening. On the 23 hits followed by a matching gun kill, median lead to death was 0.98 s. The uncalibrated threshold caught 28 hits in 95 flags. Calibration expanded coverage at a cost in precision.

* Row 3744 scored 25.9%. Exposure appeared at +16 ticks, persisted through +32 and the kill came at +63.
* Row 3660 scored 18.7%. Exposure appeared at +24 and +32 without that kill inside two seconds.
* Row 3695 scored 20.0%. The angle was already open at +8 and the kill came at +16. A timing miss.
* Row 3721 scored 17.7%. Neither the predicted exposure nor the corresponding kill appeared.

Rewind before the landmark and review from the player's perspective. Ask “What were you aiming at before you turned? Which angle did your teammate agree to hold?” Use POV evidence and available comms. A quarter-second lead makes this a review aid. Never turn an unseen opponent or an inferred sound into a player callout.

### Euclase Topaz · A review queue for late angles

For spectator review, rank eligible directed pairs after each preplant gun kill. With the strong four-bin model, take the first snapshot per round with top delayed score ≥0.15. The exploratory filter requires defender HP ≥50, no received damage event in the last 16 ticks and incoming aim error ≥5° before ranking. It uses hidden aim and must stay in the replay room. Treat 0.15 as a ranking threshold. The mean selected score was 0.214 for an observed 0.450.

| Strict development | Alerts | Delayed | Early | No sampled onset | Same shooter kills within 2 s among delayed |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 101 | 34 | 22 | 45 | 22 |
| Current filter | 60 | 27 | 11 | 22 | 16 |
| Filter 16 ticks earlier | 70 | 32 | 10 | 28 | 20 |

The current filter covers 3.4% of 1,780 rounds. Its 45% precision has a series bootstrap interval of 35–56%. Team and map refits hit 22/54 and 26/50. The wrong-defender control got 27/82 on strict. At a fixed retrospective budget of 100 rounds the current filter got 34 versus 31 unfiltered, with a paired interval of −4.5 to +10.5 percentage points. The older filter got 38. This could reflect persistent danger. There is little evidence the exact reaction tick matters here.

Median lead was 0.25 s to first sampled exposure and 1.03 s to the kill among the 16 direct kills. Only 12 of those 16 were the unique next gun death and just four had a clearly ordered second death inside two seconds. None of those four was a trade and one was a streak. That sample cannot establish whether cover failed. Six of 22 no-onset alerts still ended in a direct kill.

**Spectator examples** (zero-based landmark and flattened pair, strict current filter)

- 3761 / 37. The angle opens at +24 ticks and persists at +32. The shooter gets the kill at +71. Freeze before the opening and inspect which teammate could cover the turn.
- 3205 / 8. The angle opens at +16 and is gone by +32. No direct kill in the horizon. Avoid calling the angle fatal.
- 3661 / 38 opens by +8, too early for the target. 3721 / 19 never opens at the four samples. Keep both in the false-alarm reel.

**Player-facing review prompt** — “Which lane were you responsible for? If you switched, did a teammate confirm they had it?” Use only the player's view and available communications to answer. No live warning or claims about what anyone saw or heard.

### Euclase Zircon · When is a correct alert already too late?

The strong joint model's spectator score adds sampled exposure at any of four ticks and incoming-first damage by tick 32 on links without exposure. These categories are exclusive. At the first top score ≥.50 per round it found 384/552 on strict development (69.6%, series interval 65.8–73.0%, mean score 64.8%, coverage 31.0%). There were 168 false alerts. Of the hits, 315 were damage without an angle opening, 38 opened early and 31 opened late. Team and map refits found 399/563 and 396/554.

**The catch is time.** Stop the clock at the first of a sampled exposure and either direction of gun damage. In 11 hits contact preceded a sampled opening. Median lead was just 125 ms. Only 100/552 alerts (18.1%) hit with at least 250 ms of lead. The Topaz health, damage and aim filter raised that to 22/60 but cut coverage to 3.4%. Hidden aim makes this a replay filter only.

Among the 384 hits, 274 ended in a direct kill within two seconds and 258 had that kill uniquely first. The next distinctly ordered gun death traded the shooter in 28 and extended the shooter's streak in 17. Other outcomes include no clear second death. These counts do not measure missed trade opportunities.

**Spectator clips** (zero-based landmark / flattened link, ticks from snapshot)

- 3629 / 8. Incoming damage at +6, kill at +29, trade at +114. Rewind before contact to review the spacing that made a reply possible.
- 3019 / 18. Damage at +3, kill at +16, same shooter kills again at +67. Check the second player's sightline before calling the follow-up a mistake.
- 3715 / 7. The predicted victim deals damage first. Treat this as a direction error even though the pair fought.

**Player review** — “Before contact, who could follow your peek? What could you see or hear that made you commit?” Use the player's recording and comms to answer. No enemy location or inferred sound cue belongs in a live prompt.

**Give the reviewer more time.** Train explicitly for the opponent dealing the pair's first damage 0.25–1 s later. The factor model's first score ≥.30 in each round produced 211 hits and 308 misses across 519 strict rounds (29.2% coverage, mean forecast 37.8%, observed 40.7%, series interval 36.8–44.3%). Of the misses, 72 were too early. Median lead on hits was 0.484 s to damage and 0.727 s to a direct kill among the 142 that ended that way. The retrospective top 100 reached 54 hits, including 43 direct kills. These selections use different rules.

For a paired replay exercise, use the early/late softmax at .20 after excluding recent damage to the focal player. At 3448 / 45 the opponent hits at +28, the focal player returns damage at +47 and dies at +57. The shooter is traded at +125. At 3454 / 8 the opponent hits at +31 and kills at +48, then scores again at +125. Compare who could help before the first hit. Clip 3629 / 8 counts as a miss here because +6 leaves almost no lead.

### Euclase Quartz contact · Separate help from retaliation

Use confirmed incoming damage to start **spectator review**. Retrieve the latest qualifying forecast made 16–64 ticks earlier for that directed link. Deduplicate repeated contacts by round, tick and pair. Exclude cases where another teammate already damaged the shooter since the snapshot, including the contact tick. Select the first contact above threshold per round. The forecast is frozen, but selection uses the observed contact. It cannot serve as an advance warning.

| Strict support threshold | Rounds flagged | Hits | False alarms | Mean score | Observed | Median time to support on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No cutoff | 1,105 | 141 | 964 | 11.5% | 12.8% | 547 ms |
| .15 | 358 | 91 | 267 | 23.4% | 25.4% | 438 ms |
| .25 | 121 | 35 | 86 | 34.8% | 28.9% | 297 ms |
| .40 | 30 | 20 | 10 | 49.8% | 66.7% | 344 ms |

The .40 queue covers only 1.7% of all rounds. Its precision interval is 48–84% by series, with 20/27 in team refits and 16/26 in map refits. The readiness-only model also found 20/30 on strict. Of those 20 full-model hits, seven came before a focal gun death or while the focal player survived, 13 afterward. Only six met the trade definition. At .25, forecasts were a median 516 ms old when contact happened. Avoid inferring a decision from a fast follow-up.

**Replay examples at .25** (landmark / link, all delays from initial damage)

- 3739 / 39. A teammate hits the shooter four ticks later. The focal player survives the one-second gun window. Look for an angle already held before contact.
- 2737 / 23. Teammate damage at +8 ticks, focal death at +19 and shooter death at +59. Support and a later trade can occur in the same sequence.
- 3623 / 11. Focal death at +33 with no teammate damage inside the window. A false alert is a reason to check the sightline, never evidence of a missed obligation.

**Player review** — “Before you committed, who had a shot at the same lane? Was that angle still available when you took damage?” Answer from the player's view and team communications. Keep inferred enemy identities and unseen positions out of advice.

### Euclase Iolite · Who returns damage first?

Only use this queue after confirming the damage pair in spectator replay. The 81.3% identity score assumes someone helped and had a living alternative. It does not measure how often a prediction of help comes true. The practical test picks the first qualifying contact in a round without earlier teammate damage to this shooter since the landmark. Each candidate's score sums the chances they are first before or after a focal gun death within the next second.

| Strict updated geometry | Selected | Hits | False alarms | Mean score | Observed | Median follow-up on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any teammate ≥.40 | 101 | 52 | 49 | .552 | .515 | 227 ms |
| Particular teammate ≥.20 | 201 | 75 | 126 | .356 | .373 | 312 ms |
| Particular teammate ≥.30 | 122 | 57 | 65 | .442 | .467 | 297 ms |
| Before death or survives ≥.20 | 99 | 31 | 68 | .346 | .313 | 219 ms |
| After focal death ≥.20 | 110 | 26 | 84 | .291 | .236 | 500 ms |

The .20 named queue covered 11.3% of rounds, with series interval 29.7–45.9% for precision. Ten alerts had the wrong helper and 116 had no helper. Of the 75 correct, 36 were before or with survival, 38 after and one tied. Team and map refits found 77/198 and 75/201. The median cached frame was 94 ms old at strict selection. The original frame queue found 52/174 with a median age of 531 ms. Selection differs, so compare the paired Brier scores in REPLAY_FINDINGS to assess the update.

**Spectator clips** (landmark / directed link, zero-based player slots, ticks after contact)

- 3623 / 10. Slot 0 hits the shooter at +3, before the focal death at +36. Check for a pre-existing angle. Three ticks do not establish a conscious response.
- 3306 / 2. The focal player dies at +17. Slot 1 hits back at +24 and the shooter dies at +36. This is retaliation.
- 3739 / 39. The model picked slot 9. Slot 5 got there first at +4. Inspect both sightlines.
- 3651 / 21. The prediction selected slot 0, but nobody returned damage within a second.

**Player review** — “Before you swung, who was ready to follow? Could they see the same lane, and would your spacing let them fire in time?” Review the player's recording and communications before drawing conclusions. Keep hidden positions and inferred perceptions out of advice.

### Euclase Beryl Gate · Review the angle just around the corner

This queue starts after confirming a damage pair in spectator replay. Use the latest cached frame strictly before the hit and the first qualifying fresh contact per round. A named success requires the selected teammate to be first to damage that same shooter within one second. A lateral probe only tests whether a sightline could open from a nearby eye position.

| Strict criterion | Selected | Hits | False alarms | Mean score | Observed | Median time to help on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any teammate ≥.40 | 115 | 63 | 52 | .531 | .548 | 250 ms |
| Named teammate ≥.20 | 240 | 94 | 146 | .362 | .392 | 367 ms |
| Named teammate ≥.30 | 160 | 78 | 82 | .441 | .488 | 312 ms |

The .20 named queue covered 13.5% of all rounds. Its precision interval was 32.0–46.8%. Eight misses involved another helper and 138 had none. The 94 correct calls included 44 before focal death or with survival, 49 after death and one tie. Team and map refits found 87/237 and 93/237. At a fixed retrospective budget of 100 rounds the lateral and obstruction-only models each found 49 correct helpers on strict. The lateral model selected 29 blocked candidates with a nearby opening and got 13 right, versus 5 of 13 for obstruction alone.

**Spectator examples** (landmark / link, zero-based slots, times from contact)

- 2747 / 41. Slot 7 had no clear current probe. A 24-unit lateral offset opened one. Slot 7 returned damage at +15 ticks while the focal player survived the window.
- 4026 / 39. The focal player died on contact. Slot 6 returned damage at +36 ticks and the shooter died then. This was retaliation.
- 2983 / 4. Slot 1 scored .748 and a lateral probe opened, but no teammate returned damage within a second. Review what else demanded attention before assigning blame.

**Player review** — “Before committing, did your teammate already have the lane, or would they have needed to move first?” Check the player's view and comms. Avoid prescribing an offset or revealing an unseen opponent.

### Onyx Edge · Who comes out ahead in the next two seconds?

Offline spectator replay only. At the first strict ordered forecast of at least 70% for either side to gain more gun kills than it loses, flag 254/1,780 rounds (14.3%). Mean prediction 79.0%, observed 199/254 (78.3%). Of 55 false calls, 41 end level and 14 swing the other way. The named side wins 80.3% of these rounds, a separate outcome. Team and map refits hit 205/263 and 195/246. Median time to the first opposing casualty on correct strict calls is 359 ms, too short for reliable live instruction. The unconstrained mean tilt hits 198/253 at this cut. These are separate alert tests from the trade-constrained scorecard.

At 50%, ordered covers 698 rounds with 448 hits and 250 misses. Two development examples from this lower cut illustrate why the replay needs both sides of the exchange.

- Round key 118, tick 63717. “Slight CT edge here.” A T falls 17 ticks later, no matching CT gun death within two seconds. CT wins.
- Round key 0, tick 2947. “Barely leaning T.” Two Ts fall at +36 and +62 ticks. CT wins. The model's 50.8% lean is a poor excuse to narrate a confident read.

For player review, hide the spectator estimate. Ask “When you committed, could a teammate cover your next step? Which cue did you have yourself?” Only cite information established in that player's POV. Demo footsteps, gunfire and geometry alone cannot establish perception.

### Euclase Feldspar · A trade call has two ways to be wrong

Offline spectator use. After a gun kill, look for its killer to be the next gun casualty within two seconds. In strict development, take the first cover-model call per round above 60%, discarding ambiguous first-death ties after selection. That flags 280 of 1,780 rounds (15.7%). The mean forecast is 73.4%, with 212 actual replies (75.7%). The model names the correct responder on 186 calls (66.4% of all calls). That leaves 68 event false alarms and 26 right events with the wrong responder. Team refits get both right on 202/293 and map refits on 191/285. Median lead on hits is just 375 ms for all three. Use the replay pause button.

At the more permissive 40% cutoff, the strict model calls 601 rounds, gets 354 events and 305 identities right, with 484 ms median lead on hits. Two examples at this cut:

- Round key 4, tick 9400. “CT slot 7 just scored. Look for T slot 4 to answer.” The event forecast was 50.4%. That player gets the reply 125 ticks later, yet CT wins the round.
- Round key 75, tick 43072. The model gives a 45.1% chance that T slot 4 is the next gun casualty. No further gun casualty occurs within two seconds. A threshold crossing alone is weak grounds to name a responder.

Player review should stay in the recorded POV. Ask “When your teammate went down, what did you know about that angle? If you stepped out, who could cover your recovery?” Never pass the spectator slot predictions, unseen threats or inferred sound sources into player advice.

### Euclase Sphene · Reassess immediately after the shot

Spectator replay only. After observing the next kill, update the risk of a trade within what remains of the original two seconds. At the first refreshed trade forecast ≥40% per matched round, strict development flags 118 of 1,381 rounds (8.5%). Mean forecast 56.8%, actual 71 hits (60.2%), 47 false alarms. Team and map refits hit 78/132 and 78/130. Median lead on strict hits is 375 ms. At 60% only 42 rounds qualify and the median lead drops to 242 ms. Use this for replay selection. There is little time to react to a spoken alert.

- Round key 554 at tick 102412. “T slot 4 gets the pick, but the trade is still on.” The refreshed forecast gives 64.5% trade risk. CT slot 7 answers 11 ticks later, about 172 ms.
- Round key 0 at tick 2983. CT slot 5 gets the kill. A 45.2% trade alert fires, but the same CT takes a second T down 26 ticks later. A warning is a reason to review the exposure, not evidence of a mistake.
- Round key 96 at tick 48573. “CT slot 7 could find a second.” The repeat forecast is 45.1% and the second kill comes 500 ms later. Across 33 strict repeat calls at 40%, 19 hit and 14 miss, with a mean prediction of 51.5%.

For the shooter’s own review, pause on their POV and ask “Which angle did you clear, and how much cover could you reach before taking another fight?” For the teammate, ask “Could you cover the recovery from where you stood?” Keep opponent identities, inferred sound sources and unseen angles out of player advice. These forecasts cannot tell us whether repositioning would have won the round.

### Euclase Azurite · Flag a possible new angle before the next kill

Offline spectator review only. The event is a new line from any surviving opponent to the next shooter at the time of their kill. It is rarer than a trade. At the first forecast ≥10% per round, the forward projection model flags 401 of 1,780 strict development rounds. Six calls cannot be graded. On the other 395 the mean forecast is 16.6% and 65 hit (16.5%). That leaves 330 false alarms at this threshold. Only 32 calls identify a correct shooter and observer pair. Of the 65 hits, 24 lead to a trade by the deadline. Median lead to the next kill on hits is 719 ms. Teams hit 65/385 graded calls and maps 64/379. Use as a clip filter, not a live warning.

- Round key 626, tick 148810. The top candidate is T slot 4 coming into CT slot 5’s sightline. T slot 4 gets the kill 20 ticks later. The line opens and CT slot 5 trades 75 ticks after that. The model gave any opening only 10.4%. This is an interesting replay, not a confident prediction.
- Round key 0, tick 2854. The 11.1% alert misses. The next kill comes 93 ticks later with no qualifying new line. No trade follows within the original window.

For a player review, show only their own recorded view. Ask “If you keep moving after the shot, which angle will you need to clear next? Where could you stop with cover?” Do not reveal unseen opponents or treat a logged footstep as proof that the player heard it.

### Euclase Zincite · Predicting an angle opening

In spectator replays, flag the first currently blocked pair per round expected to gain a clear ray 250 ms later. Require an unflashed observer facing within 55 degrees and prioritize the closest aim angle. Last-tick projection flags 491/1,780 rounds. Of 464 gradable calls, 315 open (67.9%, mean forecast 67.2%) and 149 miss. In 309 hits the observer is still facing within the cone without a recorded flash. The other 27 calls are ungraded because of death or missing endpoints. At 125 ms the hit rate rises to 246/307 but there is very little lead. At 500 ms it falls to 316/622. This predicts a geometric opportunity, not recognition or a won fight.

- Round key 4, tick 5579. “Watch the angle between CT slot 8 and T slot 1.” It clears 16 ticks later and the observer remains within the cone.
- Round key 0, tick 2854. The projected CT slot 6 to T slot 1 opening fails. The same 65.3% forecast applies to both examples.

A separate movement flag selects the player most likely to fall short of half their projected forward progress. Require at least ten units of previous displacement over 16 ticks. At 80% confidence it flags 1,636 rounds, with 27 censored and 1,466/1,609 graded hits (91.1% vs mean 91.5%). That is 143 false calls. In round key 0 at tick 2983, CT slot 6 makes 15% of projected progress. In key 221 at tick 124919, CT slot 7 makes 82% despite an 89% slowdown warning. A turn can produce this label even at full speed.

For player review use only their POV. Ask “Where would your momentum take you if you kept going? When did you start to slow or turn?” Keep rival identifiers and hidden geometry in the spectator review.

### Euclase Agate • losing nearby backup

Spectator replay only. Flag a player predicted to survive gun losses for two seconds while all current allies within 800 units die to guns and at least one current rival within 600 survives. Distances are frozen and ignore walls. This cannot establish actual sight, sound, isolation or a missed trade.

At the first 40% flag per round, strict development covered 142/1,780 rounds (8%). Mean forecast 54.5%, observed 85/142 (59.9%), 57 false alarms. Median lead to final nearby ally loss on hits was 547 ms. Team and map refits hit 82/138 and 79/134. At 60%, strict hit 29/41 with only 344 ms median lead. Summed player Brier .030373 versus .036410 for uniform identities at identical counts and .030575 for pad.

- Round key 96, tick 48573. T2 at 48.1%. T3, the only nearby ally, falls 32 ticks later and T2 survives the window.
- Key 779, tick 61519. T1 at 68.1%. T3 falls 13 ticks later but T1 also falls. Counting only the first loss would falsely reward the warning.

Keep this as a replay review filter. For player review, ask “When your teammate went down, what cover could you reach?” Omit hidden opponent positions and require a player-visible or audible cue before attributing a reaction.

### Euclase Jade • who gets the return and avoids the next countertrade?

Spectator replay review. Name the opponent who will kill the landmark shooter in the next gun kill, provided the named responder is not the next gun victim after that. Both events have the same 128-tick deadline. If there is no second gun kill before the deadline, the return qualifies. This says nothing about survival after another victim falls. Five tied sequences are unscored, leaving 1,102 immediate returns and 92 immediate countertrades.

Select the first flag per round, then set aside timing ties. Of 1,780 strict rounds, a 35% threshold flagged 540 (30%), including one tie. Forecast 53.6%, observed 283/539 (52.5%). Among 256 misses, 20 got the named return but were immediately traded back. Median lead to the return on hits was 438 ms. Team and map refits hit 276/534 and 283/519. Raising the threshold to 65% reached 115/155 with 40 false alarms and 344 ms median lead. Countertrade alone is sparse. At a 10% threshold it hit 15/64 untied flags against 17.6% forecast, with 49 false alarms.

- Key 4, tick 9400. Slot 4 was priced at 50.7% to answer slot 7 without an immediate countertrade. The kill came 125 ticks later. Only three ticks remained for a countertrade, so avoid praising the escape.
- Key 1144, tick 52808. Slot 5 was priced at 78.8% to answer slot 3 and avoid a countertrade. The return came at +10, then slot 5 fell at +51. A replay can ask “After the return, where could you break contact?” Check the player's actual view and cues first. Do not reveal hidden opponents or infer what the player heard.

Summed responder Brier .074590 vs .075492 without projected lanes, .075709 with reversed rate bins and .090313 with uniform live responders. The advantage over flat timing is uncertain. Deliberately compare with a fixed follow-up window next, since late replies benefit from the shared deadline.

### Euclase Gale • spectator replay bookmarks

Use the first threshold crossing per round. All slot numbers below are zero-based. Avoid exposing hidden C4, opponent locations or hearing assumptions in player advice.

- **Plant within 12 seconds.** Route race at 65% flagged 472/1,780 rounds. Mean forecast 80.1%, observed 358/472 (75.8%), median lead 6.71 seconds on hits. Of 114 misses, 19 planted within two seconds after the deadline, 24 still later and 71 never planted. Team and map refits hit 363/471 and 365/470. Key 137 tick 72686 forecast 79.7%, plant +411 ticks. Key 276 tick 152636 forecast 84.8%, plant +843 ticks, a deadline miss.
- **C4 carrier gun death within two seconds.** At 50%, 85/122 strict calls hit, 37 missed, mean forecast 67.1%, median lead 516 ms. Key 4 tick 5579 slot 1 fell +29 ticks. Key 253 tick 145096 slot 1 had similar risk and did not fall to gunfire within the window.
- **Pickup within five seconds.** At 65%, the motion model flagged 144 of 972 eligible rounds. Mean forecast 74.9%, 105 hits and 39 misses. Review a teammate's route only after confirming they had a cue about the drop.
- **Return within one second without immediate countertrade in the following second.** At 35%, 403 rounds flagged with one tied sequence excluded. Mean 53.8%, 219/402 hits, 183 misses and 344 ms median lead to return. Key 118 tick 63717 slot 6 answered slot 1 at +17. Key 1144 tick 52808 slot 5 returned at +10 but fell at +51. The label checks the very next gun victim only. It cannot establish full survival. Countertrade itself hit just 8 of 87 untied flags at 5%, too noisy for a confident warning.

### Euclase Iris • who goes back for C4?

Spectator review only. The coordinate is the previous dropper's position, which can differ from where a tossed bomb lands. Use the first qualifying prediction per round and score the named player against the first pickup.

- At the kill tick a 65% threshold flagged 107/972 eligible rounds. Mean 73.5%, 73 correct, nine other retrievers and 25 with no pickup by five seconds. Median lead on hits was 1.17 seconds.
- At +32 ticks the same threshold flagged 78/930 still-eligible rounds. Mean 73.1%, 52 correct, six other retrievers and 20 quiet. Median lead 1.09 seconds. Team and map refits hit 53/79 and 58/83. The original deadline still applies.
- Key 157 tick 83917, slot 4 at 81.1% picked up 61 ticks later. Key 8968 tick 17332, slot 3 at 72.5% lost the race to slot 0 after 48 ticks. Key 1022 tick 192994, slot 4 at 67.8% had no qualifying pickup.
- At the kill tick, the two-second distance-budget model flagged only 22 rounds above 50%. Fifteen were correct, three pickups came late and four never arrived by five seconds. Key 4929 tick 34200 named slot 1 correctly but the pickup took 209 ticks.

For a player review, first confirm what the player knew about C4. Ask “Who was going for the pickup, and which angle could you cover?” Avoid inferring a call from movement alone or exposing hidden defender positions.

### Euclase Kite • pickup review from the spectator view

First qualifying alert per round, zero-based slots. Distinguish covering a defender from preventing damage to the carrier.

- At a 20% threshold for teammate damage on a specific defender before that defender hits the carrier, 48 of 1,276 rounds flagged. Mean forecast 36.9%, observed 25/48, 23 misses and 234 ms median lead. Team and map refits hit 31/56 and 28/55. In five strict hits the carrier also took gun damage. Key 1723 tick 47139, carrier slot 1, a teammate hit defender 7 after nine ticks. Key 837 tick 90556, carrier 0, defender 6 hit the carrier at +38 with no qualifying teammate hit.
- Incoming gun damage within two seconds at a 20% threshold flagged 75 rounds. Mean 46.7%, 45 hits, 30 misses, 38 correct first attackers among hits. Median lead 219 ms. These are replay bookmarks with little time for a live warning.
- A plant within 12 seconds at a 40% threshold flagged 158 rounds. Mean 66.8%, 113 hits and 45 misses. Median lead 5.22 seconds. Key 96 tick 52666 was followed by a plant at +294 ticks.

Use the player's own view to ask “Which approach could you watch while your teammate picked up the bomb?” Stay silent about unseen defenders and unverified voice calls. A damage event alone cannot show why someone chose that angle.

## Euclase Larch — replay the second angle

Offline spectator review only. In development key 0, tick 2983, slot 6 versus slot 0, the support forecast was 73%. A teammate hit the rival 26 ticks later, with no incoming damage from that rival in two seconds. Replay both perspectives and freeze just before the shot. For contrast, key 176 tick 89107, slot 1 versus slot 7, scored 75% and neither the teammate hit nor incoming hit occurred.

- First support flag per round at 65% covered 144 of 1,638 eligible rounds. Mean forecast 74.8%, observed 102/144, 42 false alarms, median lead 203 ms on hits. Only 30 flags succeeded more than half a second ahead. At 45% the model flagged 321 rounds with 200 hits and 121 misses.
- Requiring the teammate to beat both duelists to first damage changes the question. At 55%, 146 of 251 flags succeeded against a mean forecast of 68.7%. Of 105 misses, 52 had no qualifying damage. Median hit lead was 234 ms.
- At 65%, incoming damage flagged 562 rounds with 408 hits, 154 false alarms and mean forecast 74.2%. Only 66 hits came more than half a second later. Death to that rival flagged 149 rounds with 111 hits, 38 misses and mean forecast 72.5%.

Use this to select clips. In player review stick to their own view and confirmed teammate information. Ask “When you swung, what told you your teammate was ready to follow?” Keep hidden lines, enemy locations and inferred audio out of advice. A teammate hit preceding incoming damage cannot establish a save.

## Euclase Mist — who could punish the swing?

Spectator replay only. At development key 118 tick 63717, slot 1's one-second gun-death risk was 85%. The highest-ranked attacker, slot 6, killed them 17 ticks later. Contrast key 0 tick 2983 where slot 5 scored 64% and survived the two-second gun-death window. Pause before contact and compare which teammates had an angle on the same opponent.

- First 45% one-second alert per round covered 480/1,780 rounds. Mean forecast 63.6%, 304 hits and 176 false alarms. The predicted attacker matched 274 of the 304 hits. Median lead was 313 ms and only 78 hits came more than half a second ahead.
- Extending to two seconds at the same cut flagged 669 rounds with a 63.7% mean forecast. There were 429 hits, 240 misses and 343 correct attackers among hits. Median lead was 469 ms. At key 4 tick 9400, slot 7 died to predicted slot 4 after 125 ticks.
- Avoid announcing a trade. At a 2.5% threshold the reply chain flagged 546 rounds, averaged 4.9% and hit just 19 times. Median lead to the first death on hits was 203 ms. A second death cannot establish a planned response.

For player review use only their perspective and confirmed calls. Ask “Before stepping out, could you tell whether your teammate could follow immediately?” Keep hidden positions and estimated enemy attention in the spectator review. Treat even extreme round forecasts as uncertain.

## Euclase Nova — distinguish the current killer from the next trade

Offline spectator review, first qualifying forecast per development round. The projected attention model uses current demo poses and extrapolated lines. Actual voice calls, gaze and audibility remain unknown.

- At 65% risk for the most threatened player, 521 of 1,780 rounds flagged. Mean 78.0%, 403 hits, 118 misses. Median hit lead 453 ms, with 173 hits more than half a second ahead. Key 118 tick 63717 had slot 1 at 74% and a gun death 17 ticks later. At key 0 tick 2947 slot 5 scored 68% and survived the window.
- At 50% for the current killer to die by opposing gunfire within two seconds, 522 rounds flagged. Mean 69.7%, 359 hits, 163 misses, median hit lead 484 ms. Key 4 tick 9400, slot 7 died 125 ticks later.
- A different question asks whether the first of the next two killers will be the second victim. At 15% the model flagged 106 rounds. One tied ordering was ungraded. Among 105 graded flags, mean 20.7%, 30 hits and 75 misses. Median lead to the second kill was 1.02 s. Key 626 tick 148810 scored 17% and the exchange completed at +95 ticks. Avoid promising a trade.

For player review rewind to their own view. Ask “After that shot, which teammate could still cover your exit?” Show only information they could verify. Keep projected rival attention and unseen attackers in spectator analysis.

## Euclase Opaline — a wider net for replay trades

Offline spectator use. The replay variant uses survival-weighted training and a 1.5× immediate reply rate. At key 626 tick 148810 the first opposing gun death came at +20 ticks. The shooter died at +95. Contrast key 0 tick 2947, where the same shooter took both kills at +36 and +62. The model gave the trade 23% in the first example and 28% in the second.

- At the first 15% trade flag per round, coverage grew from 111 to 238 of 1,780 rounds. Two new-model flags were tied and ungraded. Mean forecast 22%, observed 59/236 with 177 false alarms. Median time to the second kill on hits was 1.16 seconds. This is time to completion, not time available before the opening shot.
- At a fixed budget of 200 clips selected by highest forecast per round, both models found exactly 44 trades with two ungraded ties. The apparent increase from 31 to 59 hits at the fixed threshold reflects wider coverage. Ranking remains unresolved.
- The first 65% player death flag covered 519 rounds, with a 78.0% mean forecast, 402 hits and 117 false alarms. Median hit lead 438 ms. At key 118 tick 63717 slot 1 died 17 ticks later. At key 580 tick 126185 slot 3 survived the window despite a 68% forecast.

Use the paired examples to review spacing and timing from each player's own view. Ask “When your teammate made contact, could you follow without crossing their firing line?” Keep unseen enemy positions, inferred sounds and spectator predictions out of player advice.

## Euclase Pearl continuation — replay the second angle at the kill tick

In development key 626 the original landmark was tick 148810. Freeze again at 148830 when slot 4 scores the next kill. With 108 ticks left on the original clock, the model using earlier positions and the now-known pair gave a 15% trade chance. The updated full model gave 69%. Slot 4 died next, 75 ticks later. Compare key 0 tick 2983. Slot 5 had a refreshed 32% risk and scored another kill 26 ticks later. A warning can be wrong even when the exchange continues immediately.

- First refreshed 30% flag per eligible round covered 214 of 1,380 rounds. Mean forecast 50.8%, observed 112 hits and 102 false alarms. Median hit lead from the new kill was 461 ms. Only 51 hits came more than half a second later.
- At a fixed offline budget of 100 clips, taking the strongest flag per round before ranking, matched logistic models found 27 trades with earlier features and 52 with updated features. The updated full model found 64 with 36 misses, mean forecast 66.7% and median lead 375 ms. The earlier conditional model found 31, with longer median lead among its hits (609 ms).

For spectator review, compare which supporting lines were open at each freeze. For player review use the player's own view and confirmed calls. Ask “After that kill, could you break contact before another angle opened?” Never reveal an unseen attacker or claim someone heard a demo cue.

## Euclase Quill — pause the replay a quarter second after a kill

Spectator review only. Wait 16 ticks. If the roster is unchanged and play is still preplant, ask who is most likely to die to opposing gunfire by two seconds after the original kill. Rewind through the teammate angles and changes in aim, health and gunfire. The demo cannot establish which cue someone perceived.

At a 50% threshold, the first named warning per round covered 709 of 1,779 eligible strict development rounds. It got 435 right and 274 wrong. Mean forecast 65.7%, observed 61.4%, median correct lead 281 ms. Just 140 hits had at least half a second left. The survival-only update covered 466 rounds with 293 hits. Ranking the best 100 rounds in hindsight raised hits from 80 to 86 but reduced hits with at least half a second from 20 to 17. A better highlight selector can still give the viewer less time.

For the narrower question of whether the original shooter dies next, 250 of 402 warnings hit, with 152 false alarms. In development round 4 at tick 9416 the updated forecast for shooter slot 7 rose from 47% to 56% and the shooter died next 109 ticks later. In round 253 at tick 145112 the estimate for shooter slot 1 rose from 42% to 76% but slot 7 died next 22 ticks later. Compare those clips before claiming a teammate missed a trade. Keep hidden positions and the spectator risk ranking out of player advice.

## Euclase Reed — a correct call can still come too late

For spectator review, pause 250 ms after the landmark. Count a hit only if the named player dies next to opposing gunfire with at least another 500 ms of lead and before the original two-second deadline. Earlier deaths stay in the denominator. The late-target sequence update worsened strict development Brier to 0.334286 from the time-adjusted prior's 0.332335. Among the highest-scoring 100 rounds selected retrospectively, it found 24 timely hits versus 38 from that prior. The ordinary next-victim update got 85 names right but only 21 were timely.

At the first 25% threshold crossing, the late-target sequence model flagged 788 of 1,779 eligible rounds. It found 173 timely hits, 220 correct names too late and 395 wrong or absent victims. Mean predicted 32.2%, observed timely 22.0%. Median timely lead 844 ms. Keep these as review candidates.

- Round 21, tick 16966. Slot 3 was forecast at 26% and died next 83 ticks later. Rewind to compare the sight lines before and after the turn.
- Round 4, tick 5595. Slot 1 was forecast at 38% but died 13 ticks later. A correct name with only 203 ms left misses the review goal.
- Round 56, tick 33811. Slot 4 was forecast at 48% and no qualifying death followed.

Keep the ranking in the spectator track. For a player reviewing their own footage, ask which angle they checked and which teammate could cover the next peek. Avoid claims that they heard a specific shot or knew an unseen opponent's position.

## Euclase Sable — separate immediate danger from reviewable danger

Spectator review only. Pause 500 ms after a kill, with no roster change and still preplant. First ask whether the next opposing gun death will happen in under 250 ms. Only the remaining probability goes toward naming someone with at least 250 ms to spare before that death. The original two-second deadline stays fixed.

At the first 25% crossing per round, the two-stage model flagged 891 of 1,779 eligible strict development rounds. It found 281 timely hits, 155 correct names too late and 455 other misses. Mean forecast 34.5%, observed timely rate 31.5%, median timely lead 625 ms. The previous single-stage update had 250 timely hits from 847 calls. Even after the improvement, most calls miss the stated goal.

A separate forecast about the original shooter found 153 timely returns in 505 calls, with 85 too late and 267 other misses. Mean forecast 34.8%, observed 30.3%, median timely lead 672 ms.

- In development round 0 at tick 2886, the highest timely probability went to slot 5 at 27%. The original shooter in slot 2 was close at 26% and died next 61 ticks later. The two questions lead to different clip selections.
- In round 456 at tick 55340, shooter slot 5 scored 28% and died one tick later. That clip can explain a trade after the fact. It provides essentially no warning.
- In round 35 at tick 20743, shooter slot 0 scored 31% and no qualifying death followed.

For a player review, use the player's own view and ask when they could have broken contact or waited for cover. Keep the names, hidden positions and probabilities on the spectator track. A flash event alone cannot tell us whether they could see the angle.

## Euclase Talc — how much warning does the reviewer need?

For spectator review, wait half a second after a kill, then ask who will die next with at least 250 ms left before that death. Keep the original two-second deadline. In 1,779 strict development rounds, a first 25% crossing yielded 894 calls, 281 timely hits, 160 correct names too late and 453 misses. Subtracting 0.2 from the logit reduced calls to 721 and false alarms including late names from 613 to 473. That also lost 33 timely hits. The remaining 248 hits had median lead 594 ms. Coverage was 40.5%, mean forecast 32.6% and observed timely rate 34.4%.

For the narrower original-shooter question, the same adjustment gave 131 timely hits in 389 calls, 76 correct but late and 182 misses. Keep that question separate from picking the highest-risk player.

- Round 137 at tick 72036. The adjusted estimate for slot 2 was 28%. That player died next 25 ticks later, leaving 391 ms.
- Round 0 at tick 2886. The original estimate for slot 2 was 27.5%. It would have caught the death 61 ticks ahead. The stricter rule skipped it, then selected slot 3 at tick 3142 with just six ticks left. A higher threshold can delay a call.
- Round 35 at tick 21010. Slot 9 scored 26% after adjustment, but no qualifying death followed.

At 700 retrospective calls, allowing a first crossing after either 250 or 500 ms gave 227 timely names against 245 from waiting for the later update. Both rules counted deaths from tick +48. The earlier option gave 175 hits with at least half a second to spare versus 152. If every call requires half a second, the two-clock approach found 192 hits versus 151 from waiting. A useful replay can start earlier even when a later prediction is more accurate.

Use this to choose clips. For a player-facing review, ask which angle was visible and whether a teammate could cover the peek. Do not present hidden positions, inferred hearing or spectator risk as knowledge the player had.

## Euclase Umber — when a prediction is worth interrupting a replay

Spectator use only. Give each round one alert. At 250 ms after the kill require 500 ms of lead. At the 500 ms update require 250 ms. Both target a first opposing gun death in ticks +48 through +128.

At the first 25% crossing, taking either clock produced 273 timely names in 994 rounds. Subtracting the estimated value of the next available call from the early score gave 279 in 920 rounds. Of those calls, 181 named the right player too late and 460 missed. Mean underlying probability 33.3%, observed timely rate 30.3%, coverage 51.7%, median timely lead 641 ms. The decision score after the subtraction is not a probability. Simply waiting for the second clock found 281 in 894 rounds with 594 ms median lead.

**Commentary about advantage.** At 500 ms, look for the first change of at least five percentage points from the survival-adjusted forecast using the full motion update and half health adjustment. This selected 248 of 1,779 strict development rounds. The new favorite won 163 times, below the 69.5% mean confidence. The revision reduced squared error in 155 cases. In just 30 rounds it switched the favorite, and the new favorite won 16. Treat those switches as questions to investigate.

- Round 6167, tick 141466. No living player lost health over the update window. The estimated T chance fell from 58% to 48%, and CT won. Review the sight lines and covering angles before claiming what changed.
- Round 2929, tick 158129. Slots 1 and 6 lost health. The estimate moved from 46% to 56% for T, but CT won. A swing in risk is no guarantee of conversion.

For a player review, replay their own angle and ask when a teammate could have helped. Keep the spectator model's hidden opponent information out of advice.

## Euclase Verge — a replay bookmark after a kill

At 500 ms, the first alignment-weighted revision of at least five probability points per round flagged 316 of 1,779 eligible strict development rounds (17.8%). Median time left was 35.6 seconds. The new favorite won 212 and lost 104 (67.1% observed against 70.1% forecast). The update moved toward the outcome in 190 cases. Brier on those selected moments went from 0.2155 to 0.2035. Requiring a favorite change left 24 correct and 20 wrong in 44 rounds.

In round 5825 at tick 156714, T moved from 49.5% to 60.2% and won. Round 2929 at tick 158129 went from 46.5% to 57.2% and CT won 14.3 seconds later. Use the bookmark to rewind and ask “Who could trade immediately, and who had to move first?” Review each POV before describing a response. Hidden coordinates stay in spectator analysis. Never tell a player they heard a step or received a call from these estimates.

## Euclase Wake — bookmark the approach to contact

Offline spectator use only. At 250 ms after an eligible kill, take the strongest predicted blocked pair at the first qualifying moment per round. At a 30% opening threshold, 153 of 1,779 development rounds qualified (8.6%). Mean forecast was 38.8%. A ray opened in 58 (37.9%), with 44 first clear at 125 ms and 14 at 250 ms. That leaves **95 false alarms**. Only 34 flagged pairs produced the specified next gun kill. At a 40% threshold, 27 of 62 opened and 35 missed.

Round 137 at tick 72898 scored 41.2%. A ray opened eight ticks later, but the pair did not produce the next kill. Round 2235 at tick 102568 scored 60.3% and stayed negative at both checks. Replay both at quarter speed. Ask “Who had a teammate ready to trade as the angle opened?” Check each POV for the actual information available. A negative can include an intervening casualty or phase exit. Keep hidden pair geometry out of player advice.

## Euclase Xylem — how early can we call the next duel?

Offline replay only. At 500 ms after an eligible kill, take the first qualifying prediction per round. A 50% threshold for the exact next shooter and victim flagged 451 of 1,779 development rounds (25.4%). It hit 276 times, with 175 misses including 67 quiet outcomes. The mean forecast was 62.8% and the observed hit rate was 61.2%. Median lead on hits was just 266 ms. Only 71 hits had at least half a second of warning. Asking specifically for a later pair at a 20% threshold yielded 98 hits in 518 calls (18.9% versus 26.0% forecast).

Use the replay to ask who could cover the shooter. A 10% threshold for that next shooter dying second flagged 204 rounds, with 35 hits and 169 false alarms (17.2% observed versus 16.8% predicted). Median lead to the reply was 891 ms. In round 1870 at tick 129248 the estimate was 24.2%. The first kill followed 250 ms later and the reply 406 ms after that. In round 0 at tick 2886 the estimate was 24.1%, but only one kill followed in the window. Check POV, utility and teammate spacing before discussing alternatives. Keep unseen positions and inferred sounds out of player advice.

## Euclase Yarrow — a replay call with a short shelf life

At 500 ms after a kill, use the first exact shooter–victim prediction reaching 50% per round. In strict development, 483 of 1,779 rounds qualified (27.2%). The model averaged 63.6% confidence and hit 302 times (62.5%). Of 181 misses, 67 had no qualifying gun kill. Only 77 hits gave at least half a second of warning. Median lead was 266 ms.

In round 4 at tick 9388, the 65.2% call landed 12 ticks later. In round 56 at tick 32920, a 53.3% call was followed by a quiet window. Rewind to the first kill and ask which teammate could cover the next angle. A separate 10% trade-reply threshold gave 35 hits and 169 false alarms with 891 ms median lead on hits. Keep these as spectator bookmarks. Review each POV before describing what a player saw or heard.

Avoid “he heard the flank and turned.” The measured gain survived reversing the turn direction. A better review question is “When the fight started, who could trade without crossing another angle?” Check both POVs and the utility timeline before drawing a conclusion.

## Euclase Zephyr — bookmark the moment a line opens

At 500 ms, flag the first exact shooter–victim prediction per round above a 40% threshold for the following half second. The new timing model flagged 357 of 1,779 strict development rounds (20.1%), with 193 hits and 164 misses. It forecast 53.7% against 54.1% observed. Median lead on hits was 188 ms. The previous model flagged 263 rounds and hit 147. For a later kill, a 20% threshold produced 127 hits in 552 calls with 719 ms median lead.

**Smoke openings deserve extra skepticism.** Among 52 rounds with an estimated smoke-blocked line becoming clear, a 10% pair threshold flagged 39. Only eight hit, against 33.4% average confidence. In round 6475 at tick 12464 the estimate was 39.2% and the pair landed exactly half a second later. In round 2929 at tick 158129 the estimate was 27.1% and no qualifying kill occurred in the window.

Replay both POVs from a quarter second before the bookmark. Ask “When the angle opened, could a teammate cover the exit?” Verify what each player could see. Neither the demo ray nor the flash timer establishes perception. Keep hidden positions and predictions in the spectator review.

## Euclase Zenith — use the pause button

First qualifying exact shooter–victim call per round across 1,779 development rounds. At +16 ticks the advance model uses the earlier interval timing and direct motion endpoint. At a 40% cutoff through +64 it flags 556 rounds (31.3%), hits 316 (56.8% against 58.3% predicted), misses 240 and gives only 219 ms median lead on hits. Just 40 hits give at least half a second. At +32 current rays hit 215 of 407 (52.8% against 55.8%, 192 misses, 188 ms median). For the later window after +64 through +128 at 20%, current rays buy 734 ms median lead with 430 misses in 557 calls. Keep these for replay review.

Spectator examples using local round indices and decision ticks. Round 4 at tick 9388 scores 65% with current rays and the pair connects 12 ticks later. Round 189 at 100346 scores 52% and misses despite a gun death 18 ticks later. Freeze both and compare who already holds the line and whether a teammate could respond. For player review ask “When you stopped, which angle were you holding, and could a teammate follow your peek?” Use only their own view and available team information. Geometry and sound proxies cannot establish attention or hearing.

## Euclase Arc — will a second fight follow?

Spectator replay only. Use the first qualifying bookmark in each of 1,779 development rounds. The model forecasts two more ordered gun deaths within 1.5 seconds of the freeze. At a 40% cutoff it flags 135 rounds (7.6%), hits 80 and misses 55, with 59.3% observed against 54.4% predicted. The previous model hit 48 of 90 at that cutoff. On hits the new median lead is 195 ms to the first death and 703 ms to the second. Just 11 hits allow half a second before the first.

A narrower question asks whether the shooter in the next exchange dies in the one after that. At a 10% cutoff there are 50 hits and 231 misses in 281 calls (15.8% coverage, 17.79% observed against 17.81% predicted). Median lead on hits is 273 ms to the first death and 891 ms to the reply. Mean calibration can look excellent while four out of five individual calls miss.

Local replay round 1098 at tick 31888 has a 19.3% reply forecast. The next gun kill follows 25 ticks later and the shooter dies 68 ticks after that. Round 189 at tick 100346 has a higher 21.5% estimate but the next kill after 18 ticks has no reply by the deadline. For spectator review, rewind and check which teammate could cover the first contact and whether another fight drew them away. For player review use only their own POV and available calls. Ask “When your teammate took contact, could you swing with them, or did you need to clear another angle first?” Neither example establishes what someone heard or what a different peek would have achieved.

## Euclase Bow — which fight happens second?

At the +32 freeze, bookmark the first opportunity per round where the most likely exact second shooter and victim reach 20% probability before the deadline 1.5 seconds later. Partial sharing flags 97 of 1,779 rounds (5.45%). It hits 30, matching the 30.9% mean prediction to one decimal place. Of the 67 misses, 29 have a different second pair and 38 have no ordered second death. Median lead on hits is 742 ms to the second death and just 211 ms to the first. Only one hit leaves half a second before the first exchange. Use these as spectator bookmarks.

At the broader 10% threshold, round 1221 tick 93786 gives slot 1 against slot 7 a 13.8% chance of being the second pair. Slot 7 kills slot 3 after 13 ticks and slot 1 trades slot 7 after another 32 ticks. In round 1022 at tick 192917, the 13.2% call for slot 2 against slot 8 gets the order wrong. That pair connects first, then slot 2 kills slot 9. Compare both in replay to distinguish a trade from a repeat kill. For a player's review, show only their POV and available calls. Ask “When your teammate committed, which line were you covering, and how soon could you follow?” The model cannot establish awareness or prove that following would have won the round.

## Euclase Cord — will the next three seconds favor one side?

For spectator review, pause half a second after the anchor kill. Count gun kills by each side during the next three seconds. A level exchange is a miss for either directional call. At a 45% threshold, the model using geometry and both action windows flags 427 of 1,779 rounds at the first crossing (24.0%). It gets 258 right (60.4% against 55.1% predicted), 105 even and 64 reversed. State alone gets 142 of 252 right at the same threshold. These sets differ in coverage. Among correct calls, median time to the first death is 422 ms and to the start of the final uninterrupted lead is 500 ms. Only 118 hits leave at least half a second before the first death.

Local round 0 at tick 2886 gives the CTs 73.5% to finish the window ahead. They take three gun kills, the first 61 ticks after the freeze. Round 4 tick 9388 gives CTs 58.3% but two kills 125 ticks apart leave the window even. Round 535 tick 92822 gives CTs 55.7% and the Ts take the only gun kill 25 ticks later. Replay all three together to show how a plausible read can fail. For player review, use their POV and available team calls. Ask “When the first gun went off, which line did you keep covered, and when could your teammate join you?” No hidden positions or inferences about hearing belong in player advice.

## Euclase Drift — review individual exposure before the fight

Three seconds after the original +32 freeze, take the first qualifying player bookmark per round, selecting the highest risk at that instant. A 30% threshold for gun death over the next three seconds flags 436 of 1,764 rounds (24.7%). It hits 228 and misses 208, with 52.3% observed against 47.3% predicted. Median lead is only 328 ms and 83 hits give at least half a second.

For extra review time, subtract the predicted first half-second risk from three-second risk and floor at zero. This approximate later-window score at 15% flags 792 rounds, hits 179 (22.6% against 19.0% predicted) and misses 613. In 95 misses the player dies too soon. Median hit lead rises to 1.39 seconds. Keep the wider search for offline clip selection.

Spectator examples use local round indices. At round 309 tick 169859, slot 5 has a 50.2% forecast and dies 50 ticks later. In round 21 at tick 16416 slot 3 has a 38.9% forecast and survives the window. Review both from each player's POV. Ask “After your last burst, did you have cover for the next half second, and which teammate could follow?” Restrict player advice to their own view and known calls. No unseen enemy locations or claims about what they heard.

## Euclase Ember — give the reviewer time to see the decision

In development, take the first qualifying read per round at Drift's three-second delay, breaking simultaneous alerts by highest risk. At a 30% cutoff, the reconciled survival model selects 555 of 1,764 rounds (31.5%). It identifies 282 gun deaths in the next three seconds and raises 273 false alarms. Observed frequency is 50.8% versus 47.6% predicted. Median lead on hits improves from 328 to 516 ms versus Drift. Hits with at least half a second to review increase from 83 to 143, partly because the new model flags more rounds.

For review of the setup, score death after half a second through three seconds by subtracting cumulative risks. At 20% this selects 573 rounds (32.5%), with 159 hits, 414 misses including any too-early deaths, 27.7% observed versus 27.3% predicted and 1.36 seconds median hit lead. These are selected-group averages, not complete calibration curves. Use for replay search only.

**Spectator replay.** In development round 118 at tick 64103, slot 0 scores 41.8% and dies 139 ticks later (2.17 seconds). Compare round 21 tick 16416, where slot 3 scores 45.5% and the next gun death for that player is 633 ticks away. A high score alone cannot identify a mistake.

**Player review.** Rewind to the player's own view before the bookmark. Ask “What changed after your last cue? If you swing now, can a teammate follow in time? What would you need to hear on comms to delay?” Check what was actually visible or communicated before offering advice. Keep hidden opponents, spectator risk estimates and inferred audibility out of the player's prompt.

## Euclase Foam — bookmark the setup or the follow-up?

Take the earliest qualifying bookmark per development round at the three-second read, including tied kills. These are spectator filters. The model uses information that individual players may lack.

| Bookmark | Coverage of 1,764 rounds | Hits | False alarms | Predicted | Observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First gun kill after 0.5 s through 3 s, cutoff 40% | 269 (15.2%) | 122 | 147 | 46.3% | 45.4% | 1.19 s |
| Two gun kills within 3 s, cutoff 20% | 364 (20.6%) | 130 | 234 | 33.9% | 35.7% | 1.48 s to second |

Only 46 of the 130 two-kill hits leave more than half a second before the first kill. For timing review use the setup filter. For reaction review start the clip earlier and pause immediately after the first kill. Two kills can be on the same side.

**Spectator examples.** In local round 118 at tick 64103 the setup forecast is 41.2%. The first kill comes 139 ticks later. In round 239 at tick 136328 the setup forecast is 41.4% but the first kill comes just 17 ticks later. A second follows at +62 ticks. The two-kill forecast was 26.1%. Compare round 35 at tick 21202 where that forecast reached 47.1% and only one gun kill followed.

**Player review.** Watch the first player's POV and then the teammate's. Ask each player what cue they had and when they could safely act. Compare the time taken to reach the angle with the actual gap between shots or kills. Avoid naming unseen opponents or assuming a recorded footstep was audible. A short gap alone cannot establish that a trade was available.

## Euclase Glint — find exchanges before grading a trade

Select the earliest qualifying bookmark per round at the three-second read. Keep all 1,764 eligible development rounds available for selection.

- **Two opposing gun kills within three seconds.** At a 20% cutoff the equal blend selects 389 rounds (22.1%), hits 136 and raises 253 false alarms. Observed frequency is 35.0% against 34.6% predicted. Median lead to the second kill is 1.56 seconds, but only 53 hits leave more than half a second before the first. Foam selected 364 rounds with 130 hits and 234 false alarms.
- **First killer dies next.** A 10% cutoff selects 229 rounds (13.0%). One has ambiguous ordering. The other 228 yield 29 hits and 199 false alarms, 12.7% observed against 17.1% predicted. Median lead to a hit is 1.16 seconds and the median gap between kills is 0.91 seconds. Use this only as a spectator search filter. The false alarm rate makes it a poor basis for judging a missed trade.

**Compare two spectator clips.** In local round 1849 at tick 109078 the model gives a 24.6% chance of a reply. Slot 5 kills slot 0 at +66 ticks and slot 3 kills slot 5 at +179. In round 349 at tick 4764 the reply score is 15.3%. Slots 2 and 0 kill different opponents at +1 and +12 ticks. The second clip has two quick kills without a reply.

**Player review.** Start before the first shot. In each teammate's POV, identify the earliest visible cue or confirmed call and measure time to the next available angle. Ask “Could you cover the same angle before your teammate committed? What cue would have changed your timing?” Keep spectator-only locations out of the advice. The gap between kills cannot by itself establish that a player could safely respond.

## Euclase Hinge — pick two POVs for a replay

Use the most probable unordered first matchup at the earliest read clearing 20%. Count either direction as a matchup hit. Only a hit with the predicted shooter counts as an exact result. Use all 1,764 development rounds for selection and mark ambiguous ordering separately.

With both updated heads the filter selects 755 rounds (42.8%). One is ambiguous. Of the other 754, 349 match the predicted opponents and 405 are false alarms. Observed frequency is 46.3% against 41.2% predicted. Only 233 match the exact shooter and victim. Median lead on hits is 0.50 seconds and 175 hits give at least half a second. Glint selected 589 rounds with 284 hits and 304 false alarms plus one ambiguous case. The new filter finds more clips at lower precision.

**Spectator comparison.** In local round 309 at tick 169859 the matchup of slots 3 and 5 scores 56.2%. Slot 3 kills slot 5 after 50 ticks. In round 0 at tick 3078 slots 3 and 5 score 24.8%, but slot 3 kills slot 6 four ticks later. The second clip illustrates why a likely shooter can still be paired with the wrong opponent.

**Player review.** Rewind before the first turn. Watch both POVs separately and ask “What was the first cue you could act on? Was your crosshair already covering the angle, and could you stop before firing?” Check visible movement and the player's own weapon state. Avoid inferring an unseen position or telling the player they heard a recorded step.

## Euclase Inlet — distinguish a reply from a second kill by the same shooter

Use separate spectator searches for the first killer dying next and the first killer shooting someone else next. Take the earliest read above 10% for each search in 1,764 eligible development rounds. No future order filter is used to select clips.

- **Reply.** The pooled second-matchup model flags 231 rounds (13.1%). One order is ambiguous. Of the remaining 230, 31 hit and 199 are false alarms. The observed 13.5% trails the predicted 16.9%. Median hit lead to the second death is 1.17 seconds and the median gap is 0.92 seconds. Only six hits leave more than half a second before the first death. Hinge found 30 hits with 199 false alarms.
- **Repeat shooter.** Only five of 59 alerts hit, with 54 false alarms. Observed frequency is 8.5% against 14.5% predicted. Median hit lead is 1.09 seconds. The sample is too small to rate player decisions.

**Spectator review.** At local round 2218 tick 95095 the repeat score is 10.6%. Slot 5 kills slot 3 after 51 ticks, then slot 1 another 19 ticks later. In round 608 at tick 143547 a similar 11.5% alert precedes two kills by different players, slots 8 and 7.

**Player review.** Start before first contact. From each teammate's POV ask “Could you see the same angle when the first shot came? What changed before your next move?” Use only the player's own cues and documented calls. A reply prediction alone cannot establish an available trade or a missed responsibility.

## Euclase Jolt | Bookmark the first casualty side

Take the earliest read per round where one side has at least 50% probability of scoring the next gun kill within three seconds. Strict development flags 262 of 1,764 rounds (14.9%). One is ambiguous. Of 261 resolved flags, 170 hit and 91 miss. Observed frequency is 65.1% versus 62.2% predicted. Median hit lead is only 0.28 seconds and just 57 hits leave at least half a second. Raising the threshold to 60% yields 107 hits, 38 misses and one ambiguous order, with median lead down to 0.19 seconds.

**Spectator review.** Local round 309 at tick 169859 scores 62% for the team of slots 0–4. Slot 3 kills slot 5 after 50 ticks. Compare round 1098 at tick 32080. The same team scores 86%, yet slot 8 kills slot 2 after 119 ticks. Replay from before the prediction to see how the angle changes. The forecast identifies a side, with no guarantee about the specific duel.

**Player review.** Rewind before the peek and use only your own POV, available sound and documented calls. Ask “When I committed, could a teammate cover my angle? Which cue changed my decision?” Leave the answer open if the replay lacks audio or comms. Use the score to select clips for review. The lead is too short for reliable live advice.

## Euclase Knell | Rewind to the wound

Use the first qualifying score in each of 1,052 strict development rounds with a recent gun hit and both players still alive.

- At 12% predicted chance that a teammate hits the attacker next, the logistic model selects 60 rounds (5.7%). Eleven hit and 49 miss. Observed frequency is 18.3% versus 25.0% predicted. Median hit lead is just 0.14 seconds. None leave half a second.
- At 50% chance of the attacker dying to gunfire within three seconds, it selects 218 rounds (20.7%). There are 119 hits and 99 misses, with 54.6% observed versus 62.2% predicted. Median hit lead is 0.42 seconds and 48 hits leave half a second.

**Spectator clips.** At round 4037 tick 131332, slot 3 hit slot 7 twelve ticks earlier. The teammate-answer score is 45.4%. Slot 8 hits slot 3 ten ticks later. Compare round 1535 tick 135777, where slot 2 hit slot 7 fourteen ticks earlier. Despite a 37.5% teammate score, slot 2 hits slot 7 again six ticks later. The ordering alone cannot establish a rescue or missed trade.

**Player review.** Rewind before the first damage. From your own POV, which angle could you cover before the shot? Which sound or call can you actually verify? Check whether movement had already started before contact. Ten ticks is only 156 ms. A teammate might already have been firing. These are offline bookmarks with frequent false alarms.

## Euclase Lumen | Review the teammate's angle before the hit

Use the first qualifying alert in each of 1,052 development rounds with an observed wound and both participants still alive.

- At 12% predicted chance of a teammate landing the next relevant hit on the attacker, fresh aim flags 104 rounds (9.9%). There are 29 hits and 75 false alarms, 27.9% observed versus 25.7% predicted. Median lead is 0.14 seconds. Only two hits allow at least half a second.
- At 50% predicted chance of the attacker dying to gunfire within three seconds, 295 rounds qualify (28.0%). There are 180 hits and 115 false alarms, 61.0% observed versus 64.4% predicted. Median lead is 0.45 seconds and 81 hits allow half a second.

**Spectator clips.** In local round 4037 at tick 131332, slot 3 hit slot 7 twelve ticks ago. With a five-tick-old snapshot the helper score is 35.3%. Slot 8 hits slot 3 ten ticks later. Contrast round 608 at tick 143547, where the shot refresh replaces a three-second-old pose with the current tick. Even at 44.0%, slot 8 hits slot 2 again three ticks later, before a teammate answers. A fresh angle can still lose a very short race.

**Player review.** Start the clip before the first shot. From each player's own POV check whether their crosshair was already covering the angle and whether they could act before the second hit. Only use demonstrable cues or recorded communication. These scores are for choosing replay clips. They cannot establish that someone heard the fight or missed a save.

## Euclase Merit | Who breaks a half-second firing lull?

For offline review, bookmark the earliest qualifying read in each of 1,764 development rounds. Among simultaneous candidates take the highest predicted probability of a particular quiet player damaging a particular opponent first. The threshold is 20%.

- Within one second, the model flags 296 rounds (16.8%), with 123 hits and 173 false alarms. Observed frequency is 41.6% against 39.6% predicted. Median lead on hits is 0.27 seconds. Only 29 leave at least half a second.
- Within half a second, it flags 184 rounds (10.4%), with 77 hits and 107 misses. Observed frequency is 41.8% against 40.5% predicted. Median lead is 0.17 seconds.

**Spectator clips.** Revisit round 608 at tick 143547. Lumen's teammate-answer alert missed because slot 8 hit slot 2 again first. Merit asks a different question. It gives slot 0 a 75% chance of damaging slot 8 as its own first target within one second. That happens nine ticks later. In round 239 at tick 136328, slot 5 is forecast to hit slot 2 at 51.8%, yet damages slot 3 first after 35 ticks. Review the intervening change in angle.

**Player review.** From the player's own POV, pause before the first shot. Which angle were you holding? What did you see or hear before you moved the crosshair? Verify the replay audio or a recorded call before attributing a reaction. The 69.7% target accuracy in the research notes applies only when a hit is already known to occur under the stated roster restrictions. Use the false alarm counts above when judging bookmarks.

## Euclase North | Will the plant arrive in twelve seconds?

For offline review take the first read per round where the predicted probability of a plant at one specific footprint within twelve seconds reaches 60%. Combine the carrier model's timing with the coverage model's conditional destination forecast. Score all 1,764 development rounds before excluding any ordering ties.

The model flags 539 rounds (30.6%). There are 424 hits and 115 misses. Mean predicted probability is 79.9% against 78.7% observed. Median lead is 5.33 seconds and 239 hits leave at least five seconds. All 115 misses are timing or no-plant failures. At 90% there are 190 hits and 15 misses with median lead down to 4.13 seconds.

**Spectator clips.** At local round 276 tick 152860 the model assigns 81.3% to footprint 2, with slot 0 the last estimated carrier. The plant follows 619 ticks later. Round 253 at tick 143407 has the same estimated carrier slot and footprint and scores 75.2%, but the plant comes 2,031 ticks later. Review what delayed the commitment. The score cannot explain it alone.

**Player review.** From the player's POV, what information supported a commitment? If a teammate left their angle, which route could you still cover? Use only observed cues and documented calls. The carrier estimate and opposing positions belong to spectator analysis.

## Euclase Orbit | A plant can be likely while the retake is wide open

**Spectator only.** Take the first joint probability of at least 35% per round for each event. Each requires a plant within 12 seconds. Score all 1,764 development rounds. Lead is measured to the plant on hits.

| Subsequent event | Alerts | Hits | False alarms | Mean forecast | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Detonation | 266 | 123 | 143 | 48.0% | 46.2% | 5.61 s |
| Completed defuse | 111 | 49 | 62 | 46.0% | 44.1% | 5.47 s |
| Named CT alive one second before blast | 203 | 87 | 116 | 48.0% | 42.9% | 5.92 s |
| Named CT starts the first attempt | 15 | 5 | 10 | 41.7% | 33.3% | 2.08 s |

The named survivor alert covers 11.5% of rounds. Of 116 misses, 29 have no timely plant, 74 have a timely plant without a blast and 13 have a blast with the wrong survivor. Use these as review bookmarks. The first-attempt sample is too small for dependable live calls.

**Compare two clips.** At local round 433 tick 45188, the model gives CT slot 7 a 47.7% joint chance of lasting until one second before the blast. The plant follows 341 ticks later and the forecast hits. In round 936 at tick 152024 it gives the same slot number 37.6%. A plant follows 414 ticks later and the bomb detonates, but that defender is already dead by the checkpoint. The same slot number does not imply the same player.

**Player POV review.** Pause when the plant becomes apparent. Who called a kit? Who could cover the first player crossing, and how long would a trade take from your angle? Check only the recorded POV and available communications. Keep hidden positions, inferred enemy inventory and future outcomes out of player advice.

## Euclase Pivot | How long did a teammate have to respond?

**Spectator bookmarks.** Take the first qualifying forecast in each of 1,764 development rounds. At 25% probability of a plant in 12 seconds followed by an opposing gun kill within eight seconds of planting and before any defuse attempt, 480 rounds qualify (27.2%). There are 155 hits and 325 misses, including 103 late or absent plants. Mean forecast 33.8%, observed 32.3%. Median warning on hits is 5.14 seconds to plant and 8.66 seconds to the kill.

At 8% probability of a timely plant with the opening killer traded within two seconds before any tap, 256 qualify. Only 25 hit (9.8% versus 9.6% forecast). With 231 false alarms this is a weak search filter.

**Compare replies.** Local round 722 tick 36846 precedes the plant by 386 ticks. CT slot 7 kills T slot 2 at plant +1481 ticks. T slot 3 kills CT slot 7 just three ticks later. In round 2137 tick 53909 the plant follows 568 ticks later. CT slot 5 kills T slot 2 at plant +412, and T slot 3 replies 28 ticks later. Three ticks alone cannot establish a reaction to the death.

**Player review.** Rewind before contact. Was your teammate already covering the angle? What could you see, what sound was actually available, and was there a call? Separate an existing crossfire from a deliberate response. Keep unseen enemy positions and inferred knowledge out of advice.

## Euclase Quiver | Was the second player already holding the angle?

Across 477 eligible development rounds, take the first 40% forecast naming a teammate who will hit the enemy in the duel within two seconds while their ally is still alive. Either side can trigger. With multiple possible helpers this flags 85 rounds (17.8%), with 42 hits and 43 misses. Mean prediction 50.6%, observed 49.4%. Median lead on hits is 0.156 seconds. Only two hits leave half a second. Use this for replay review. A live warning would usually arrive too late.

**Spectator clips.** In local round 4067 tick 146754, slot 7 has just hit slot 0. Slot 3 hits slot 7 eleven ticks later, two ticks before slot 0 dies. This counts as support despite the death. At round 1111 tick 40164 the model gives slot 4 a 77.6% chance of helping slot 0 against slot 6. Slot 0 dies six ticks later with no qualifying hit from slot 4.

**Player review.** Rewind a second before the hit. Could you already cover your teammate's crossing? What changed in your view, and was a shot or call available before you turned? Keep hidden opponents and spectator probabilities out of the advice.

## Euclase Relay | Turning toward a noisy angle

Start half a second after plant and check once each second until the first defuse attempt or round end. Select the first threshold crossing per round, taking the highest score at that tick. Keep the source's bearing frozen at forecast time. A turn means reducing angular error by at least ten degrees within a second. A player can do that without seeing or shooting the opponent.

| Offline bookmark | Eligible rounds | Alerts | Correct | Misses | Mean forecast | Observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turn after steps alone, 40% | 584 | 429 | 211 | 218 | 49.3% | 49.2% | 0.500 s |
| Turn after gunfire, 40% | 390 | 295 | 153 | 142 | 52.0% | 51.9% | 0.375 s |
| Damage the source within two seconds, 10% | 589 | 145 | 34 | 111 | 14.9% | 23.4% | 1.086 s |

**Spectator comparison.** In local round 253 at tick 145662, slot 2 has a 42.6% turn forecast toward slot 8 following a step report. The turn threshold is crossed 24 ticks later, then damage arrives at +116. In round 399 at tick 29998, slot 8 scores 49.7% toward slot 0 but does not reach the threshold within a second. Neither example establishes which cues were heard.

**Player review.** Watch from the player's perspective. Which lane was already covered? What sound or call, if any, would justify leaving the angle? Compare the cost of a turn with holding for the teammate. Do not tell the player where the unseen opponent stood.

### Euclase Spur · Who is ready to trade?

For spectator replay only. Start the clip before contact and ask which teammates already cover the same lane. The closest survivor may need a fresh peek while a distant teammate can fire immediately.

* **Round 2068, tick 24574.** The trade forecast is 19.7%. Slot 6 kills slot 3 after 17 ticks. Slot 1 returns the kill at +101 ticks. At the forecast, slot 1 was about 1,802 units away and already aimed within one degree along an estimated clear line. Slot 4 was closer at 1,132 units but the ray was blocked. Review the shared angle before attributing the reply to a fast reaction.
* **Round 96, tick 53952.** The forecast is 18.0%. Slot 1 kills slot 5 at +13 ticks. Slots 8 and 9 are both within 500 units of slot 1, but both estimated lines are blocked. Neither trades within two seconds.
* **Round 253, tick 145790.** Revisit the earlier step clip two seconds later. The most likely ordered pair was 2 against 8. In fact 2 kills 9 at +7 ticks and 8 kills 2 at +29. A successful trade forecast can still tell the wrong story about the victim.

Take only the first crossing per round on 679 development rounds. A 15% trade threshold flagged 126, with 27 hits and 99 false alarms. Mean forecast 20.3%, observed 21.4%. On hits the median lead was 1.08 seconds to the return but only 0.28 to the opening. At 50% for an exact ordered opening, 96 of 182 were correct, 86 false alarms, mean 57.9% versus 52.7% observed. Only 22 correct calls led by at least half a second. These are clip selectors.

**Player perspective.** Pause before swinging. Which teammate can cover your lane from their current position? Would they need to cross cover first? Check what you could actually see and what was communicated. Keep opposing locations, ray tests and model probabilities out of player advice.

### Euclase Wane · One exposed player or a collapsing defense?

Use the first threshold crossing per development round for each spectator bookmark. The survival model uses recent health loss and estimated sight. Defuse attempts use projected route closure.

| Mark | Eligible rounds | Alerts | Hits | False alarms | Mean forecast | Observed | Median lead on hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Highest-risk slot dies within two seconds, 40% | 679 | 377 | 239 | 138 | 58.7% | 63.4% | 0.36 s |
| Entire side of two or more dies within two seconds, 5% | 663 | 111 | 21 | 90 | 12.6% | 18.9% | 1.03 s |
| First defuse attempt within five seconds, 40% | 679 | 148 | 87 | 61 | 53.0% | 58.8% | 2.88 s |

**Spectator examples.** Round 535 at tick 94215 is a 3v2. The model gives only 9.3% to a wipe. Slot 6 falls after 14 ticks and slot 8 after 66. Contrast round 253 at tick 145790. The forecast correctly marks slot 2 at 70.8% risk. Slot 9 dies first, slot 2 falls to the return at +29, and both teams still have a survivor after two seconds. In round 96 at tick 54016, the 79.6% call on slot 1 misses even though two other players die within the window. Check identities before narrating a successful warning.

**Player review.** Freeze the clip before the first peek. Could you and your teammate cover each other without both committing to the same angle? Which of you could still reach the objective if one had to fall back? Review from your own camera and available calls. Only 97 of 239 correct individual marks led by at least half a second, so use them to find clips for review.

### Euclase Cleat · A turn can end without damage

Mark the first eligible forecast of at least 45% per development round. If several qualify together take the highest. The event is a ten-degree improvement in aim toward the source's position at the read within one second. Bearings can overlap. A follow-up requires the player's first subsequent firearm damage to that source to occur strictly after crossing the turn threshold and within two seconds of the read.

| Spectator filter | Eligible rounds | Marks | Correct turns | False alarms | Mean estimate | Observed | Median lead | Follow-ups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step without a shot | 601 | 472 | 283 | 189 | 60.1% | 60.0% | 0.375 s | 10 |
| Shot | 428 | 337 | 218 | 119 | 62.7% | 64.7% | 0.375 s | 16 |
| Either, report model adds ≥10 points | 91 | 85 | 60 | 25 | 66.4% | 70.6% | 0.250 s | 11 |

**Spectator script.** Round 96 at tick 53952, slot 8 turns toward slot 1 by +8 ticks and deals damage at +64. The forecast rose from 48.8% to 63.6% with source features. Look back at Spur's example. This damage did not produce a return kill within the trade window. In round 7151 at tick 186964, a step report precedes slot 1 turning toward slot 7 at +16 and damaging that player at +80. In round 5050 at tick 109845, a 69.3% forecast for slot 7 toward slot 4 misses entirely within the second.

**Player review.** Watch only your perspective. What information was available before you moved your crosshair? Did anyone cover the angle you left? Pause before the outcome and compare the decision with holding. Avoid telling a player the unseen source's position or claiming they heard a particular sound.

### Euclase Vane · Check the sightline before calling a handoff

**Spectator replay.** In round 10428 at tick 5842, slot 0 begins aligned toward slot 5. At +24, slot 0 has turned away and teammate 1 has a newly aligned, estimated clear line. Slot 1 hits 5 at +62. Keep the clip rolling. Slot 9 damages 1 at +85, +94 and +102. Review the risk the second player took as well as the initial hit. The demo does not tell us whether the switch was called.

In round 137 at tick 73193, the model gives slot 3 a 64.2% chance of a clear, aligned opportunity within one second. Checking every 16 ticks misses it. The eight-tick check catches the line at +8, and slot 3 damages 8 at +15. Contrast round 359 at tick 12102, where the 52.6% call has no quarter-second confirmation or damage to the marked opponent in the next two seconds.

| First spectator mark per round | Eligible rounds | Calls | Correct | False alarms | Forecast | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No teammate aimed at the old bearing on departure, 40% | 662 | 442 | 226 | 216 | 47.2% | 51.1% | 0.375 s |
| Newly aligned teammate, 10% | 662 | 215 | 25 | 190 | 12.3% | 11.6% | 0.625 s |
| Actor gains an aligned clear line, 40%, 16-tick check | 648 | 206 | 102 | 104 | 50.8% | 49.5% | 0.375 s |
| Same calls, eight-tick check | 648 | 206 | 117 | 89 | 50.8% | 56.8% | 0.250 s |

Only one of the 25 correct new-alignment marks passed the moving-target check for the first newly aligned teammate. Use the broad marks to find clips, then inspect the cameras.

**Player review.** Before changing angles, what could you confirm about your teammate's line? If they took contact, could you help them without crossing another exposed lane? Check the timing from both friendly perspectives without supplying unseen opponent locations.

### Euclase Flint · How fast does the encounter unfold?

Use the first threshold crossing per round. The last row starts a separate clock immediately after both players survive a hit.

| Spectator bookmark | Eligible | Calls | Correct | False alarms | Forecast | Observed | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear aligned opportunity within 1 s, 50% | 648 | 298 | 207 | 91 | 70.0% | 69.5% | 0.203 s |
| Damage within 2 s, 35% | 648 | 312 | 143 | 169 | 50.6% | 45.8% | 0.578 s |
| Return damage before death within 1 s, 50% | 375 | 133 | 85 | 48 | 57.4% | 63.9% | 0.125 s |

**Spectator clips.** Round 295 at tick 160713, projecting both players raises the opportunity estimate from 23.5% to 52.2%. Slot 3 gains the estimated opening at +57 ticks and damages 7 at +80. Slot 7 hits back three ticks later. Slot 3 kills 7 at +93. Three ticks cannot distinguish a conscious reaction from fire already underway. In round 399 at tick 30766, slot 6 against 3 scores 53.3% but neither the opening nor damage arrives in the forecast window.

**Player review.** Rewind before contact. Did you have room to stop before firing? Could a teammate have traded if you lost the duel? Check the friendly cameras and calls. Only three correct return marks led by half a second or more. Use these for replay review.

## Euclase Cant • Was the burst already underway?

**Spectator replay.** Round 295, tick 160905. Slot 3's estimated line to slot 6 opens 46 ticks later. Fire and damage follow another 16 ticks later. In round 663 at tick 9141 the model gives 76% for an opening within a second and misses. Show the model as a replay bookmark. Even a clear geometric line cannot tell us who noticed whom.

First strict crossing per eligible round, highest probability on ties. At 50% for an opening within one second, 302/648 rounds trigger, 211 correct and 91 false. Mean prediction 69.1%, observed 69.9%. Median correct lead 188 ms with only 33 at least half a second early. At 35% for a damaging reply from the later landmark, 124/310 rounds trigger, 61 correct and 63 false. Mean prediction 44.2%, observed 49.2%. Median correct lead 156 ms, just three at least half a second early. Suppress the slow-shot cue entirely at 20% with 51 misses in 54 calls.

**Player review.** “Rewind a quarter second before you took damage. Were you already firing? Step through your next two shots and check where your crosshair went as you slowed down.” Use the player's own view and shot timestamps. A regular firing interval alone cannot show that the hit triggered a reaction, that footsteps were audible or that a teammate called the play.

## Euclase Loom • Check both ends of a trade

**Spectator replay.** Round 253, tick 145797. Slot 2 kills slot 9. Slot 8 is 169 units from the victim, already within 2.3° of the killer's bearing. Slot 8 damages slot 2 after 15 ticks and kills them after 22. “The second player was already holding that line. The trade takes just over a third of a second.” Contrast round 359, tick 11574. Slot 9 is within 4.6° when slot 3 kills slot 5. The model gives slot 9 a 58% trade chance. Slot 9 deals damage after 77 ticks but fails to trade within 128 and dies to slot 3 at +205. Show the missed conversion alongside the success.

**How often is this useful?** At the first 35% crossing per round, picking the highest candidate probability for ties in time, 75 of 457 eligible rounds trigger. There are 42 correct player-specific trades and 33 false alarms. Mean prediction is 56.2%, observed 56.0%. Median lead among hits is 352 ms and only 15 reach half a second. Forecasting a linked exchange before either death at a 10% cutoff gives 12 hits and 117 false alarms across 679 eligible rounds. Suppress that cue. Use the later signal for offline review.

**Player review.** “Pause just before your teammate falls. Which angle were you covering? From your own view, could you support the same fight without crossing your teammate's path? Check what cover you could return to if the first burst missed.” Review the player's POV and known team information. The [SCOPE.GG trade guide](https://blog.scope.gg/trade-kills-en/) inspired the spacing check. Being lined up can also expose the second player. Avoid telling someone to swing based on a spectator-only estimate.

## Euclase Keel • When the trade and the objective diverge

**Spectator replay.** Round 2068, tick 24591. Slot 6 kills slot 3. Slot 1 trades the shooter 84 ticks later, but T wins the round. At the original death, the replay estimates 10.23 seconds remaining and negative travel margins for both CTs. “The trade lands, but look at the clock. How long would it take either CT to reach the bomb and finish?” Avoid claiming a missed defuse was inevitable. In round 28128 at tick 72878, slot 6 looks like the only CT with enough time and gets a 66% next-death estimate. Slot 3 dies eight ticks later instead.

**Coverage.** Take the first crossing each round, highest probability on simultaneous calls. At 25% for a specific next casualty, 135 of 456 eligible rounds trigger, 67 correct and 68 false alarms. Average prediction 44.0%, observed 49.6%. Median correct lead 0.50 seconds, with 34 at least that early. The immediate trade cue at 40% gives 31 hits and 22 false alarms in 53 rounds. Mean estimate 53.9%, observed 58.5%, median lead 0.31 seconds. With multiple CTs but only one estimated feasible defuser, the next-death cue at 25% fires twice in 25 rounds and misses both. Suppress this specialist alert.

**Player review.** “When your teammate went down, how much time did you have left after allowing for your route and your kit? Who had agreed to cover the defuse?” Review only the player's own clock cues, kit, route and known teammate calls. Spectator travel estimates and opponent locations stay out of player advice.

## Euclase Warp • Keep the trade window in the replay

**Spectator replay.** Round 2068, tick 24591. Slot 6 kills slot 3. The combined next-casualty model puts 32% on slot 6, who dies 84 ticks later. “The shooter goes down just over a second later. Rewind to see when a second angle opened.” In round 722 at tick 38713, slot 7 kills slot 2. The model flags slot 3 at 47%, yet slot 7 dies three ticks later. At 64 ticks per second that gives under 50 ms. Inspect what was underway before the kill.

**Bookmark quality.** Average the local next-death estimates and the transferred estimates with fire and step reports. Take the first 30% crossing per round, choosing the highest probability on simultaneous calls. Across 456 eligible rounds the blend flags 112, with 56 hits and 56 false alarms. Predicted 49%, observed 50%. Median correct lead is 414 ms and 26 hits lead by at least half a second. The local model alone gets 57 of 110 correct. Keep the local model for now.

**Player review.** “Back up half a second before the first kill. Were you already holding the angle or moving into it? Where could you break contact after the shot?” Show the player's own movement and crosshair. Do not assign a reaction to footsteps or gunfire from demo timing alone.

## Euclase Weft • Did the turn start before the tap?

**Spectator replay.** Round 20351 at tick 124493. Slot 9 starts defusing. Slot 3 is 25.7° off the bomb bearing, moves farther away at +8 ticks, then closes to 7.3° at +32 and deals damage at +43. A footstep from slot 9 is recorded in the preceding quarter second. “The turn comes after the start, but there was already movement near the bomb.” Round 20751, tick 164576, makes a useful counterexample. Slot 3 had already turned from 51.8° off to 28.2° before slot 9 started. At +8 the angle is 7.3°. The first subsequent gunshot from slot 3 arrives only at +131. Avoid claiming what the player heard.

**Next-casualty bookmarks.** Use the first 30% crossing per round, highest probability on ties. The 25% kill-weight model with sound reports triggers in 128 of 456 eligible rounds. It identifies the next casualty correctly 63 times with 65 false alarms. Mean prediction 51.4%, observed 49.2%. Median correct lead is 578 ms and 33 hits lead by at least half a second. Keel's local model calls 110 with 57 hits, 53 false alarms and 406 ms median lead. The mixed model gets six more right and twelve more wrong. Keep these for offline review.

**Player review.** “Start half a second before the defuse. Which angle were you already holding? When you turned, who was covering the angle you left?” Use the player's own view and known calls. A demo marker alone cannot tell us the sound reached a player.

### Euclase Heddle · Replay the reply

**Spectator replay only.** Before any tap, flag the first scheduled read where the CT with most estimated defuse slack has at least .30 modeled risk of dying within two seconds. Duel uses both teams' poses, including obstructed bearings. With equal training weight per read, strict development calls covered 320/679 rounds. Of 370 rounds with at least one eligible positive read, 135 were correctly flagged. Mean forecast 46.2%, observed 42.2%, 185 false calls, median true lead 0.344 s and only 59 hits with at least half a second. Team and map precision was 43.2% and 42.4%. Equal training weight per round gave 120/367 hits against a 45.9% mean forecast. Lowering the frame threshold to .20 gave 153/420 hits, 35.3% predicted and 0.578 s median lead. These are replay bookmarks.

- Round 6499, tick 26767. Slot 7 has the most estimated slack. The model gives 42.8% risk. The CT dies 20 ticks later, a teammate kills the shooter within two seconds and CT wins. Review the spacing before the first death.
- Round 189, tick 101423. Slot 7 takes damage but survives the window despite a 45.6% estimate. Count this as a false alarm. In total 57 of 185 false alarms included damage from a T.
- Among .30 calls with another live CT and a T firearm kill of the selected player, CT won 6/8 with a teammate firearm reply on the killer within two seconds versus 8/58 without one. The .20 cut gives 14/17 and 10/69. Small overlapping samples, different rosters and clocks, and replies observed only afterward. These numbers cannot estimate the effect of forcing a trade.

**Player review prompt.** “Before you cross, who has the kit, and can your teammate cover the same angle in time? Pause on your own view and check the gap.” Keep spectator risk and enemy locations out of the prompt.

### Euclase Weave · Call the duel before the kill

Spectator replay only. Use one first crossing per round. At .35 the strict exact shooter and victim call fired in 446/679 rounds, with 189 hits and 257 false alarms. The mean forecast was 49.8% against 42.4% observed. Median correct lead was .313 s, with 74 hits at least half a second ahead. For a longer opening, subtract the estimated first 32 ticks of risk within the early bin, assuming the same conditional pair mix. At .15 this gave 76 correct calls beyond half a second in 397 calls, 321 misses and median hit lead .781 s. Mean forecast 20.5%, observed 19.1%.

For any teammate returning the kill within two seconds of the first kill, .10 gave 35 hits in 235 calls across 113 rounds containing a target. Mean 14.8%, observed 14.9%, median lead .547 s to first kill and 1.266 s to reply. Naming the responder at .10 gave 12/90 hits, 78 false calls, 13.7% mean vs 13.3% observed. Only four hits gave at least half a second before the first death. Use for replay selection, skip live warnings.

- Round 7151, tick 187028. The top pair was 1 attacking 7. Slot 5 led the independent responder ranking at 25.4%. Slot 7 fell 35 ticks later and slot 5 killed 1 another 77 ticks later. CT won.
- Round 96, tick 54016. The 44.3% call had 8 killing 1. Nine ticks later 1 killed 8. The contact was imminent but the direction was wrong. Avoid declaring a duel won before it resolves.

Player review prompt using only friendly information and the player's own view — “Freeze before the peek. Which teammate can follow you, and how long until they have the same angle?”

### Euclase Shuttle · Who will start the defuse?

**Spectator replay.** Mark the first time any CT has at least .15 estimated probability of being the first starter within four seconds. Choose the most likely slot. The state and facing model issued 187 calls in 679 strict development rounds. It identified the right starter in 62 of 161 rounds containing a target. Among 125 false alarms, 10 had the wrong starter and 115 had no tap within four seconds. Mean forecast 28.6%, observed 33.2%. Median correct lead 2.31 seconds, 53 hits at least a second early and 38 with a T still alive at the tap. Team and map refits hit 60/189 and 65/187.

A control exchanging motion and facing among live teammates across both stages hit 69/189 at the same cutoff. The full-grid score advantage did not guarantee better first calls. Use the estimate to select clips for review.

- Round 3815 at tick 198079. Slot 7 was 217 units away without a recorded kit. Estimated first-start probability 53.5%. Slot 7 started 107 ticks later with a T still alive. CT won.
- Round 2853 at tick 103732. The forecast picked slot 9 at 19.1%. Slot 7 started 213 ticks later. Review when the two players settled on their roles.
- Round 359 at tick 12038. The forecast favored slot 8 at 58.1%. There was no attempt. The replay label alone cannot tell us why.

**Player review.** “Pause when you enter the site. Who has the kit, who is closest, and who has called the defuse? If you’re covering, which angle can you hold without blocking your teammate?” Keep the model's spectator-only information out of the prompt.

### Euclase Bobbin · The next move after a death

Spectator replay only. Wait half a second after the kill. Require both sides alive, the shooter alive, no intervening casualty and no tap yet. Select the most likely eligible player on the first qualifying call per round. All lead times start at this later read.

- **Approach.** At .50 with multiple CTs left after losing a CT, 43 of 57 calls were correct, 14 false, across 177 eligible rounds. Of those, 87 rounds contained an advance target. Mean forecast 71.1%, observed 75.4%, median lead .422 s and ten correct calls at least half a second early. The earlier-motion model hit 29/42. Closing distance is different from committing to the defuse.
- **Trade.** At .20, the current alignment and exposure model named the right teammate on 34/75 calls, with 41 false alarms across 436 eligible rounds. There were 82 rounds with a target. Mean forecast 42.6%, observed 45.3%, median lead .234 s and nine hits at least half a second early. Too late for a dependable live warning.
- Round 2068, tick 23720. After slot 5 fell, CT 6 was forecast at 61.4% to advance. The player met the distance threshold 43 ticks later. No defuse attempt followed and T won.
- Round 96, tick 53997. Slot 8 had a 74.5% estimated chance of returning the kill. The player dealt damage after 19 ticks and died after 28 without the return. Review the cost of a second exposure before calling it a missed trade.

**Player review.** “Pause on your own view after your teammate falls. Were you already moving toward the bomb? Which angle could you actually see, and could another teammate cover your crossing?”

### Euclase Spool — spectator trade watch
First .20 crossing every eight ticks through +32 named 69 correct in 166 calls across 456 rounds (97 false, mean forecast 38.52%, observed 41.57%). Median correct lead .4375 s, 30 at least half a second vs 22 at death only. Round 7151 tick 187071 flagged slot 5 with 69 ticks to spare. Round 96 tick 53965 flagged slot 8 who damaged the killer without trading. Keep names spectator-only. Ask players what their own angle and comms allowed them to cover.

### Euclase Braid — call the return and survival separately

**Spectator replay.** After a qualifying kill, check every eight ticks through +32. At the first .50 crossing per round take the highest-scoring surviving ally of the victim. The target is a firearm return on the killer by +128 with no recorded death of the returner through that deadline. A separate kill can occur in between. At 64 Hz the deadline is two seconds from the original kill, so a late return has less survival time to satisfy.

On 456 eligible development rounds, 108 contained a possible success. The strict cover model called 74 rounds and got 49 right (66.2%, series interval 56.3–75.9%, mean forecast 68.3%). Three of 25 false alarms got the return but died. Correct calls had median lead .344 s, with 32 at least .25 s early and only 13 at least .50 s early. Round 1251 tick 123783 rated slot 0 at .817 to return on slot 6. The return came 79 ticks later and slot 0 survived the deadline. In round 2666 tick 11973 the .551 call on slot 2 got the return on slot 9 after 17 ticks, but slot 2 died before the deadline.

**Early warning remains weak.** For the separate task of naming any return with at least half a second of lead, match 166 calls retrospectively by unlabeled round maxima. Strict hits were 30 using raw return risk, 22 using a direct lead target and 32 combining return probability with conditional timing and cover (difference vs raw +2 [−5,+9]). Team and map refits gave +2 and −3. At a fixed .10 for the latter model, 33 of 172 calls were timely, 28 more named the right player too late, and the mean forecast was .167 against .192 observed. These results support replay review only.

**Player review.** “Freeze your POV as your teammate falls. Which angle can you clear from here? If you swing, what can your teammate cover, and where can you fall back?” Keep opponent locations, slot forecasts and spectator rays out of player prompts.

### Euclase Filament — spectator replay pairing

At the first .75 crossing per round, name the highest-probability unordered pair for the next qualifying death within eight seconds. Restrict calls to reads with at least two possible opposing pairs. Of 663 eligible development rounds, 560 had a possible hit. Strict calls covered 310 rounds and got 248 right (80.0%, series interval 75.3–84.1%, mean forecast 84.5%). Team and map refits gave 243/303 and 251/317. Of 62 misses, 22 had no qualifying event and 40 involved another pair. Median correct lead was .422 s. Only 49 correct calls led by at least one second. This is useful for finding replay moments. Picking the winner is harder. Across all reads including 1v1s, a separate .45 directed threshold got 201/428 right.

**Replay examples.** Round 845 tick 101191 rated slots 2 and 8 at .959. Slot 2 killed 8 after 209 ticks (3.27 s). Round 1289 tick 137693 rated slots 0 and 8 at .805, but slot 6 killed 0 just 19 ticks later. In round 96 tick 54016 the pair was right and the favored direction was reversed nine ticks later.

**Earlier warnings.** At 346 calls across all rounds, retrospective thresholds matched by unlabeled round maxima, a one-second lead model gave 117 timely hits vs 68 raw (+49 [27,71]). The 229 failures included 34 correct pairs called too late. Mean forecast .416 vs .338 observed. Filtering raw scores to blocked rays already gave 108 hits, and requiring both flash-discounted focus scores below .5 gave 125. Neither difference from learned timing was clear. At fixed .30 the timing model gave 147/436, median successful lead 2.78 s. Next test reliability against simple focus filters.

**Player review.** Keep names and unseen positions in the spectator track. Ask “Which lane did you have covered? What did your teammate call, and what could you still see when you turned?”

### Euclase Hank — spectator bookmarks for a change in aim

Compare the same read using current angles vs replacing only one live player's yaw and pitch with values from half a second earlier. Keep the first read per round where the player's probability of scoring the next qualifying kill rises by at least .20 and their team's direct round forecast rises by at least .02. Break simultaneous ties by largest shooter increase. These are differences between model inputs at one instant, not measured gains from a decision.

Strict development produced 100 bookmarks in 679 rounds, 49 hits and 51 false alarms. Mean current forecast .480 vs observed .490 [series interval .391,.594], median correct lead .438 s, 21 hits at least .5 s early and 11 at least one second early. Team and map refits gave 45/100 and 39/96. In round 663 at tick 9333, slot 1 turned from −43° yaw to roughly 0°. The shooter estimate rose .150 to .400 and the T forecast by .137. Slot 1 scored the kill 104 ticks later. In round 189 at tick 101807 slot 7's shooter estimate rose .112 to .341, but someone else scored the kill 39 ticks later.

**Earlier forecasts.** With multiple pairs possible, first .40 crossing of an equal mix of the contact model and Filament's lead estimate gave 90 timely pairs in 261 calls. Of 171 failures, 30 got the pair right too late. Median hit lead 2.68 s, forecast .450 vs observed .345 [.302,.387]. Keep these overconfident calls offline. The .40 focus-filter cutoff gave 62/161. Its score describes raw event risk before the lead requirement.

**Player review.** Show only the player's view and own angle change. Ask “What prompted that turn? Which part of your previous angle was still covered, and what could you hear or confirm with a teammate?”

### Euclase Ply — who might meet in the next one to eight seconds?

**Spectator only.** Restrict to reads with more than one opposing pair possible. At each read estimate survival to one second, then a qualifying next death by eight seconds conditional on reaching the one-second mark, then allocate that probability over unordered pairs using directed map distances. Select the highest scoring pair at the first crossing in each round. A kill before one second fails the lead requirement.

At a fixed .50 cutoff the route model called 296 of 663 eligible development rounds. It got 140 right (47.3%, series interval 40.8–53.5%, mean forecast 56.1%). Of 156 false alarms, 46 had the right pair too late. Median successful lead was 2.42 s. Team and map refits got 142/290 and 138/296. At a retrospective equal volume of 200 calls per model, strict timely hits rose from 73 with Hank to 99 (+26 [9,45]), including a median 2.47 s of warning. Team and map gains were +27 and +32. This comparison matches thresholds by unlabeled round maxima, so it does not specify a live cutoff. On blocked pairs alone the route model scored 100/200 vs 72/200 for Hank.

**Replay examples.** In round 276 tick 153703, slots 3 and 6 were only 334 units apart in a straight line, with an obstructed ray. Estimated route lengths were 1,548 and 609 in opposite directions. The .531 call found the pair 385 ticks (6.02 s) before the kill. In round 399 tick 30382, the .552 call for 3 and 8 failed when a different pair resolved the next death 119 ticks later. No prediction of the winner is implied.

**Player review.** Show only the player's view and confirmed team information. Ask “Which entrance can you actually reach in time to help? If you turn to cover it, who takes your current angle?” The spectator model uses positions the player may never have known.

### Euclase Twill

Freezing first .50 multi-pair calls and fitting an offset on three inner series folds per outer training set moved mean strict forecast .561 to .461 against 140/296 correct within 1–8 seconds. Brier .258496 to .257165 remains worse than constant .50. Full named chain at .06 called 279/679 rounds, 27 correct, 252 false. Only five hits led the opening death by a second. Spectator review only. Round 7151 tick 187028 saw slot 1 kill 7 after 35 ticks and 5 answer 77 ticks later. Round 399 tick 31854 predicted 3 killing 6 then 9 replying, but no firearm reply followed. After the kill the base review caught 50/124 with median .398 seconds remaining. For player review ask what they could see and what teammates called before choosing to swing or hold.

### Euclase Batiste

Spectator replay only. The first eligible call each round picks the highest forecast at that tick. For a wall line opening within half a second, the timing-bin model at .30 called 77 of 422 rounds. It caught 54 of 93 possible rounds with 23 false calls. Mean forecast .595 versus .701 observed (series interval .609–.793), team refit 55/79 and map refit 53/80. Median lead was just nine ticks (.141 s), with only 16 hits leading by a quarter second. A ray does not establish what a player saw through smoke, flash or their field of view.

Demanding first exposure 16–48 ticks ahead at .15 caught 24 of 69 possible rounds in 74 calls. Of 50 misses, 13 opened too soon. Predicted .323 versus .324 observed [.215, .437], median hit lead .406 s, six hits at least half a second early. Round 9199 tick 26212 put slot 8 against slot 4 at .421. The line opened 19 ticks later and 8 traded after 44 ticks. Round 19803 tick 31651 scored .508 but the line never opened in the next second. Use these to index review clips. For the player, start from their own view before the swing and ask which angle they had covered, what they heard or were told, and whether a teammate could follow in time.

### Euclase Voile

For spectator review, freeze the first raw .20 crossing per round and choose the highest scoring directed pair on that tick. First damage was correct on 66/167 calls with 101 misses and .258 s median lead. Exact next firearm kill within two seconds was correct on 57/198 calls across 456 eligible rounds, with 206 rounds containing at least one possible hit. Median hit lead .391 s, 22 hits led by half a second. Of 141 misses only four extra pairs converted within two seconds in any order. In 33 the opposite direction was first and 77 had no unique first kill.

Mean forecast .406 versus .288 observed. Three inner series partitions within each outer training set recalibrated event odds and attribution temperature. Mean .383, fixed-call Brier .188488 to .182334 [difference −.009730, −.002698]. Full multiclass Brier did not improve. Recalibrating just the selected alerts reached mean .371 but Brier .188313. Keep as clip discovery only.

Round 17446 tick 170629 saw slot 4 hurt 9 six ticks later and kill 9 after 25 ticks. In round 4067 tick 146767 the .911 favorite 3 killed 7 at +23, but 2 killed 8 at +19. For player review restrict playback to their own view and available communications. Ask which angle they were covering when the shot sounded and whether they could support a teammate without abandoning the bomb route. Demo events cannot establish what anyone heard.

### Euclase Serge

Spectator clip selection at an observed death. A route leader here has at least one teammate alive and removing them lowers the team's best exp(−route distance/500) by more than .01. At the first .20 crossing per round, calls that this player would be the next firearm victim within two seconds hit 35/117, with 82 false alarms across 388 eligible rounds and 112 possible hits. Mean estimate .389 versus .299 observed, median lead .438 seconds and 16 hits with half a second of lead. Eight-tick-old angles actually hit 42/116, a warning about threshold selection.

For a named CT starting defuse within four seconds, the current gaze model hit 16/50 across 456 rounds with 44 possible hits, 34 false, .404 forecast versus .320 observed and median lead 1.898 s. Round 28423 tick 48587 gave slot 9 a .612 chance and the attempt began 150 ticks later. Round 25858 tick 25348 put .884 on slot 8, but slot 6 started 682 ticks later. Player review should use their own view, clock and team communications. Ask who was taking responsibility for the defuse and whether a backup could reach it if the first player went down.

### Euclase Challis

For spectator replays, bookmark the first scheduled read per round where the simple next-state model shifts win probability by at least four points from the direct model. On 142 of 679 rounds it triggered, with 94 correct calls and 48 false calls for which side dealt the first opposing HP damage within one second. Median lead .203 s, 39 hits led by at least a quarter second. Mean predicted win for the side gaining probability was .595 versus .655 observed. On these same selected reads, round Brier .1688 beat .1924 direct, while Warp scored .1592. The shift measures disagreement between win models. Damage probabilities require separate calibration.

For the first qualifying multi-player call, freeze each player's view separately to half a second earlier while holding current geometry fixed. Pick the player whose current view contributes most to that side's shift, requiring a positive contribution. The unique first damage dealer was correct on 61/105 calls, 44 false, with 24 correct leads of at least .25 s. Nearest opponent selection got 40.0%, uniform 27.5%, and a simple current sight-alignment rule 59.0% versus attribution's 58.1%. No demonstrated advantage over sight alignment.

Round 1382 tick 50404 changed T win from .786 to .596. Freezing CT slot 9's view removed .161 of the change. That player dealt first damage 43 ticks later. In round 18383 tick 224064 slot 3 had a .192 sensitivity but no opposing damage occurred within a second. Replay from the player's own perspective and ask what prompted the turn and which teammate could cover the previous angle. The models cannot establish perception, intent or causal credit.

### Euclase Poplin

Spectator-only prediction of a named player dealing first damage in ticks 33–128. Take the first qualifying read each round among players with a living teammate. At .25, the staged projection called 310 of 663 eligible rounds with 87 hits and 223 misses. Of the misses, 55 were early and 87 had no hit by two seconds. There were 503 rounds with a possible hit. Mean forecast .343 versus .281 observed, median hit lead .859 seconds and 32 hits at least one second ahead. Team and map refits hit 81/315 and 82/308.

At the separate single-stage .16 cutoff, keep the 358 selected times and sides fixed. The model hit 71 versus 54 for choosing by current sight alignment. They disagreed 98 times, with 22 versus five correct respectively. The advantage disappears when early hits count. The unprojected learned ranker hit 72. Projection helps estimate the timing more reliably than it identifies a different teammate.

In the staged replay, round 13776 tick 20844 scored slot 6 at .656 and first damage came from that slot 39 ticks later. Round 11743 tick 232813 gave slot 6 a .709 estimate. That slot dealt damage after 94 ticks, ten ticks too late to be first. In a player's review use only their own view and communications. Ask when they expected contact and which teammate could follow the swing.

### Euclase Dimity

**Spectator replay only.** For each round take the first scheduled read with a player above the raw cutoff and at least one living teammate. Break simultaneous calls by highest probability. The player must uniquely deal the first opposing damage at ticks 33–128, including non-firearm damage. The two-stage shared-target forecast at .16 flagged 454 of 663 eligible rounds. It hit 84 of 503 rounds with a possible hit. Of 370 misses, 81 had contact too early and 182 had no qualifying damage in two seconds. Median lead on hits was .86 seconds, with 29 at least one second ahead.

At .16 mean confidence was 25.0% versus 18.5% observed [14.8%, 22.3%]. Within each training fold hold out a third of series by random partition, replay selection on those scheduled reads and fit a penalized log-odds intercept per cutoff. This reduced mean confidence to 22.2%, with uncertain Brier change −.00175 [−.00476, +.00132] across 3,000 series draws. At .35 it reduced 43.1% to 33.3%, still above 39/154 observed (25.3%). There were as few as 13 calibration calls in one fold. Higher thresholds also shift the call time. Keep these as bookmarks.

Round 21695 tick 15204 gave slot 8 a recalibrated 49% and that player dealt first damage 42 ticks later. In round 11989 tick 85582, slot 1 scored 56% and did deal first damage, but after only 25 ticks. This is a timing miss. For the player's review, replay their own POV and ask what they could see or hear before moving and which teammate could follow. Keep hidden positions and future duel identities out of advice.

### Euclase Calico

**Spectator bookmarks.** Require two or more live players per side. Take the first scheduled read per round with a directed pair probability at least .30 in the averaged forecast. In 464 eligible rounds, 388 had a qualifying event at some eligible read. There were 317 calls and 122 exact hits, with a median lead of .36 seconds. Only 16 exact hits gave a full second of warning. The forecast averaged 46.8% versus 38.5% observed [32.4%, 44.3%] over 3,000 series resamples.

Of the 195 misses, 71 had the right two players but the opposite winner. At those same call times, naming just the pair was correct 193/317 times. Selecting by combined pair probability at .70 instead gave 145/194 correct, 49 false alarms, .33 seconds median lead and 85.0% expected versus 74.7% observed. Only 90 of those 145 went the predicted way. Use this to find fights to review. Avoid declaring the winner.

Round 7026 tick 121200 is a useful trade clip. Slot 1 killed slot 7 after 97 ticks and slot 6 returned the kill 92 ticks later. Round 27466 tick 11084 is a counterexample. The model gave slot 9 an 86% chance of killing slot 1 next, but slot 1 killed slot 9 after 25 ticks. For player review, replay the player's own view and audio. Ask when they expected contact and whether a teammate could follow. Neither the hidden opponent's location nor a future response belongs in the advice.

### Euclase Sateen

**Spectator replay only.** With at least two players alive on each side, flag the first pair each round at .20 probability of a qualifying next kill between those players at ticks 33–128. The aim precision race hit 98 of 348 calls in 464 eligible rounds. Requiring a blocked, smoke-free line that opens under projected movement hit 90 of 213. Precision rose from 28.2% to 42.3% (paired series difference +8.7 to +19.8 percentage points). False alarms fell from 250 to 123 and hits fell by eight. Changing eligibility also changes call time. The prior motion window produced 82/188, so the freshest movement has no clear precision advantage.

The specialist blend on projected openings hit 102 of 259 with 157 misses and .98 seconds median lead. It expected 35.1% versus 39.4% observed [32.8%, 46.8%]. There were 51 hits at least one second ahead. The race picked the correct winner in 64 of the 102 hits. Prefer marking the potential encounter over predicting a winner.

Round 7223 tick 222496 flagged a possible opening between slots 4 and 9. Slot 9 killed slot 4 after 107 ticks. Round 17225 tick 41938 flagged slots 0 and 6, but the kill came after only 27 ticks. For player review show only their POV and known communications. Ask when they expected the angle to open and whether a teammate was ready to follow. A demo footstep flag alone cannot establish that they heard it.

### Euclase Tartan

**Spectator replay.** Require two or more live players per side and a currently blocked, smoke-free pair whose projected line opens within a second. Bookmark the first qualifying read per round. A hit means this pair supplies the next death by opposing firearm in ticks 33–128, in either direction.

At .20, the combined model marked 263 of 328 eligible rounds, finding 100 of 184 possible hits. It expected 38.0% and hit 38.0% [31.2%, 44.9%] in 3,000 series draws. Of 163 misses, 25 were premature deaths, 109 had no qualifying death, and 29 involved other players. Median lead was .97 seconds. Of 100 hits, 47 gave at least a second of warning, 63 picked the winner correctly and nine led to trades. At .30 there were 96 hits and 116 misses. Selection time changes with the threshold.

Round 23961 tick 140657 scored slots 1 and 7 at 57%. Slot 1 killed slot 7 after 69 ticks. In round 10846 tick 5539 slot 9 killed slot 2 after 41 ticks and slot 1 traded 87 ticks later. Round 19984 tick 118895 scored slots 1 and 9 at 71%, but no qualifying death occurred in the window. In player review, stick to their own view and communications. Ask when they expected contact and who could cover the angle. Leave opponent forecasts in the spectator analysis.

### Oxford — a better duel forecast still misses most calls

Spectator replay only. On strict development, take the first eligible call per round at 20% delayed pair probability (ticks 33–128) in the blocked, projected opening group with at least two survivors each side. The pair was right on 100 of 263 calls. Updating direction fixed eight and broke three, taking exact calls from 63 to 68. That leaves 195 false alarms. Mean forecast 24.92%, observed 25.86% (series interval 20.44–31.37%). Median correct lead .96 s, 32 correct with a full second. Even at 70% conditional direction confidence only 28 of 84 were exact.

* Round 24062 tick 28458. Slot 1's conditional chance against 5 moved from .593 to .395. Slot 5 killed 1 after 52 ticks.
* Round 6454 tick 283062. Slot 3's chance against 6 moved from .554 to .419. Slot 3 killed 6 after 35 ticks. Same kind of switch, wrong result.

For player review, freeze on the player's own POV. Ask which angle they could cover and whether a teammate could trade based on visible information and actual comms. Keep predicted opponents and demo-only cues out of advice.

### Lyon — replay attribution versus advance calls

A spectator can freeze a known traded kill and ask which teammate had the best opportunity to answer. Among 93 such deaths with multiple candidates, lateral access and escape probes picked 67 correct at the earliest read (72.0% mean confidence, median 92 ticks before the kill) and 73 at the last read (76.1%, 35 ticks). Both tests supply the opening pair and the fact that someone traded.

* Round 22650 tick 154809. Slot 9 killed 2 after 83 ticks. The model put 99.2% conditional probability on slot 4, who answered 47 ticks later.
* Round 27466 tick 11596. Slot 3 killed 7 after 48 ticks. Slot 6 got 92.8% conditional probability, but slot 5 answered after 18 ticks. Inspect both POVs before interpreting a clear lateral ray as an available swing.

Without those future facts, take the first Oxford + view forecast per round above a 10% inclusive threshold. Predicting any return covered 235 of 679 rounds with 46 hits, 189 false alarms, 16.3% expected and 19.6% observed (series interval 14.1–25.0%). Median correct lead to the opening death was 0.56 s. Naming a helper covered 142 rounds with 18 hits, 124 misses, 16.4% expected and 12.7% observed (7.1–19.1%). None of the 18 had a full second of lead. Keep these as spectator review filters. For player feedback, use the player's own view and recorded calls to ask whether they could follow their teammate's contact safely. Never supply hidden positions or assume a recorded step was heard.

### Nimes — next duel replay calls

Spectator only. Take the first scheduled read per round with at least two alive on both teams and at least 40% predicted probability of any qualifying death in the chosen window. Compare the most probable ordered pair at identical call times.

* Ticks 1–128 covered 378 of 679 rounds. The joint model gained seven and lost five versus Oxford, giving 128 correct and 250 misses. Forecast 34.1%, observed 33.9% (series interval 28.4–39.0%). Median correct lead .61 s, 31 with a full second.
* Delayed calls (ticks 33–128) covered 296 rounds. Eight gains and five losses gave 74 correct and 222 misses. Forecast 24.4%, observed 25.0% (19.8–30.6%). Median correct lead .98 s, 36 with a full second. Both changes in accuracy are uncertain.
* Round 28692 tick 31898. The delayed prediction changed from slot 7 killing 1 to 7 killing 4 (28.3%). The latter happened 40 ticks later. Round 10621 tick 101155 reversed 8 killing 3 into 3 killing 8 (36.4%). The original call was right at 65 ticks.

Use these to select clips. In the player's POV, check which angles a short strafe might expose and whether the player had a teammate able to cover. Verify the path, visible utility and recorded calls before offering feedback. Do not name an unseen opponent or assume that demo cues were perceived.

### Arles — forecasting which side loses more players

Spectator replay only. On the first read per round with two or more alive on both sides and at least 45% probability of one side losing more players within two seconds, Arles flagged 254 of 679 rounds. Counts cap at two per side. Correct on 140, with 114 false alarms including ties. Mean forecast 56.3%, observed 55.1% (series interval 48.1–62.1%). Correct calls led the first death by a median .34 s. Only 18 had a full second. Cant flagged 167 rounds at this threshold, 88 correct. Different coverage prevents a paired accuracy claim.

Round 27694 tick 34074 gave 90.3% for more CT losses. One CT died 11 ticks later and no T died within the window. Round 19984 tick 118959 gave 78.1% for more CT losses. Nobody died until tick +192. Avoid turning the model's confidence into a claim that a player made a mistake.

The stricter delayed ordered-pair call at 40% event probability got 71 of 296 correct, 225 false, matching Oxford's hit count. For player discussion, review the visible crossing angle and whether a teammate could follow safely using the player's own POV and available communication. Never reveal unseen opponents or infer a heard cue from a demo flag.

### Avignon — can we flag a fight before sightlines open?

Spectator review filter. With at least two alive per team and no clear static wall ray between opponents, take the first read per round forecasting at least 50% chance of any death within two seconds. Avignon flagged 229 of 679 rounds with 149 hits and 80 false alarms. Predicted 65.8%, observed 65.1% (series interval 57.9–71.9%). Correct warnings led by a median .95 s and 67 gave a full second. Arles had 144 hits and 78 misses on 222 calls. Coverage changed, so these are different sets of clips.

* Round 18594 tick 107511. The model gave 91.8% for any death. Slot 4 killed 9 after 48 ticks. The model did not identify those players in this call.
* Round 19511 tick 14514. Even at 96.7%, the first death took 503 ticks. Treat confidence as a reason to inspect the replay, never as proof of a mistake.

In player review, replay the approaching angle from the player's POV. Check whether the teammate was close enough to follow the swing and what was actually communicated. Leave unseen positions and inferred hearing out of advice.

### Aix — replay attribution and advance warnings are different questions

Spectator retrospective. Given the identity of an opposing source and exactly one half-second turn among eligible teammates, the relative-axis model selected the right teammate on 316 of 488 first qualifying rounds versus 266 for state alone. Mean forecast 64.6%, observed 64.8% (series interval 60.3–69.5%). If multiple sources qualified at the same tick each model selected its highest-confidence candidate.

For advance review, take the first one-second forecast per round at or above 25% for an off-angle pair blocked at all four samples. The linear model produced 595 calls among 679 rounds, 169 hits and 426 false alarms. Mean forecast 35.7%, observed 28.4% (25.0–31.7%). Correct calls led alignment onset by a median .375 seconds. High confidence can reflect gaze already moving.

* Round 11817 tick 273029. Slot 9 began 28.3 degrees off slot 3's frozen bearing and aligned after four ticks. The forecast was 84.2%.
* Round 22330 tick 132736. Slot 1 began 27.1 degrees off slot 9's bearing. Despite an 80.6% forecast, the qualifying alignment never occurred within one second.

For a player review, hide enemy outlines and ask which angle the player was clearing, what they could hear on their own recording and which angle a teammate covered. A turn toward a blocked bearing alone cannot establish a sound reaction or a good decision.

**Review trade spacing from the teammate’s POV.** Pause before first contact, hide enemy outlines and ask which lane the teammate could cover on the entry and how far they would have to move to cover it. Then replay their POV with utility visible. In the spectator audit, 378 of 580 candidate reads with a clear geometry ray did not yield the credited return kill within two seconds. A clear ray alone cannot justify a missed-trade warning. The audit uses the eventual shooter and victim identities, so keep its score out of live player advice.

**Spectator replay exercise.** At a shot after half a second without gunfire, pause and forecast motion one second ahead. At a 70% advance threshold, 379 of 5,070 player reads qualified. Of these, 311 met the target and 68 were false alarms (82.1% observed versus 85.6% predicted on average). The threshold caught 311 of 1,145 advances. Overlapping reads count separately.

* Round 10028 tick 3365. Slot 5 moved 132 units along the frozen bearing toward slot 1 (99.3% forecast).
* Round 5553 tick 6678. Slot 9 moved 64 units in the opposite direction despite a 98.2% forecast toward slot 1.

For player review, hide outlines and ask which angle the player was already moving to clear and what new information justified continuing or stopping. Keep the shooter location and model score in spectator review.

**First wound review, spectator only.** Among 853 teammates at the first eligible wound in each round, a 20% risk cutoff flagged 52 reads. The average forecast was 38.1% and 18 of 52 died within two seconds (34.6%). This caught 18 of 48 deaths with 34 false alarms. Median lead among hits was 71.5 ticks, about 1.12 seconds. At 50% only 5 of 11 flagged players died despite an average forecast of 69.7%. These small samples do not support live warnings.

* Round 27433 tick 179764. Slot 9 was assigned 93.4% risk and died 45 ticks later.
* Round 19015 tick 173708. Slot 9 was assigned 88.0% risk and had no recorded death within two seconds.

Use both clips together. From the player's view, pause when the teammate takes damage and ask which angles are already covered, what information reached the player and which route allows a trade. Reserve opponent positions and scores for the spectator pass.

**First-wound alert follow-up.** At the same 20% cutoff, restricting proximity to clear opponents as an extra feature flagged 54 of 853 helper reads. It caught 19 of 48 deaths with 35 false alarms. Median lead among hits was 79 ticks (1.23 seconds). Separately recalibrating the original model caught 16 deaths with 32 false alarms. The small reduction in false alarms came with fewer correct alerts. Keep this for spectator clip selection.

**Review the second angle.** When a teammate takes damage, freeze the replay in the helper’s POV and ask which lane would be left uncovered if they turned to help. Check the actual call and utility before judging the decision. In the spectator pass, among 92 first-wound helper reads followed by gun damage, another opponent landed the next hit in 50. This is a reason to review coverage, not evidence that the helper should have anticipated an unseen opponent.

**A new angle can open without a hit.** At the wound tick, straight-line projection flagged 152 potentially opening pairs. Only 24 met the full opening-then-first-hit criterion, leaving 128 false alarms and missing 79 qualifying sequences. Median lead from the projection to damage among hits was 40.5 ticks. On first wounds only, the rule caught 2 of 19 sequences with 24 false alarms. Use these as spectator review examples.

* Round 4067 tick 146754. The static ray from slot 9 to helper 2 opened 24 ticks later. Slot 9 dealt the first firearm damage at +47 ticks.
* Round 10163 tick 91345. The ray from slot 7 to helper 0 opened at +64 ticks. No firearm damage to the helper followed within the two-second window from the wound.

From the player POV, ask what the movement was meant to cover and what information was available before the step. Keep hidden positions and the future ray out of the prompt.

**Spectator clip selection at the opening.** The opponent-aim model flagged 22 of 361 openings at 70%. Six were false alarms. It caught 16 of 103 qualifying first hits, with median lead 16 ticks (0.25 seconds). Mean forecast among flags was 80.2%, observed 72.7%. This leaves little time for a warning.

* Round 21170 tick 199048. Slot 3 hit helper 7 four ticks after the sampled opening (76.1% forecast).
* Round 15681 tick 105215. Slot 2 did not hit helper 6 within the remaining window despite a 79.9% forecast.

Rewind before exposure and ask the player which angle they were prepared to clear. Show opponent aim only in the spectator pass.

**Earlier flags are noisy.** At 16 ticks after the wound and a 10% cutoff, the round-balanced aim model caught 38 of 89 qualifying sequences with 292 false alarms. Weighting each pair by the inverse square root of its round's pair count caught 37 with 182 false alarms. Median lead to the hit among those 37 was 39 ticks (0.61 seconds). The mean forecast on 219 flags was 19.2%, with 16.9% observed. These are pair-level counts with repeated situations. Use for spectator review only.

**One spectator clip per episode.** With uniform training weights and a 55-clip budget at +16 ticks, 10 clips identified the correct pair, four contained a qualifying hit on a different pair, and 41 had no qualifying sequence. Median lead on correct flags was 35.5 ticks (0.55 seconds). Scores over overlapping pairs overstate the number of distinct clips available. Keep these rankings for offline review.

**Ranking update at +16 ticks.** The separate pair ranker found 13 correct threats in 55 spectator clips. Two clips had the right episode but the wrong pair and 40 lacked a qualifying sequence. Median lead on hits was 39 ticks (0.61 seconds). The model caught nine of 19 qualifying first-wound episodes in a 33-clip budget. These are small development samples. Keep the result in offline review.

**Spectator replay selection at +0.25 seconds.** Among the same 554 eligible episodes, separate top-55 lists found 4 correct pairs with damage-time features, 7 refreshing motion, 10 refreshing opponent aim alignment and 13 refreshing everything. The best list still missed on 42 clips. Use alignment to prioritize manual review only. It cannot establish that either player saw or heard the other.

**Replay lead time for a defuse start.** For retrospective review of the top fifth of CT approaches ranked by two-second start probability, movement and aim found 25/30 at 100 units with median lead 0.44 seconds. At 200 units they found 18/53 with 0.85 seconds of lead versus 21/53 for distance and state. At 350 units they found 6/93 with 1.63 seconds of lead. Lead is measured only on hits. Better average probability scores at 200 units did not improve the short list. These flags include fakes and stay in offline review.

**One replay flag per CT approach.** Across 266 entries, 71 CTs started within two seconds. A 0.50 threshold at entry caught 15 with 22 false alerts. Updating through half a second caught 35 with 37 false alerts. Through one second this reached 41 with 41 false alerts and 0.69 seconds median lead on hits. Only one of the last six additional hits had at least half a second of lead. The 0.70 threshold caught nine with five false alerts. These exploratory counts use the first threshold crossing per player per round. Keep flags in spectator review.

**Half-second minimum warning.** At the first 0.50 crossing the strict direct model gave 15 timely, zero late and 24 false alerts versus 27 timely, 14 late and 41 false for the original model. At 0.45 the direct model gave 24 timely, one late and 41 false. At 0.40 it caught 32 of 71 starts early but generated 58 false alerts. None of these settings improved both timely detections and false alerts over the original threshold. Keep this exploratory comparison offline.

**Early replay flags with recent turns.** At 0.40 the movement-history model caught 41 of 71 starts with at least half a second of warning, median 0.92 seconds on those hits. The same threshold on instantaneous movement caught 32. Both produced 58 false alerts and two late alerts. Turns without braking caught 40 with 56 false alerts. The false-alert burden still limits this to offline review.

**Matched replay lists.** Among 93 flags per model, movement history yielded 37 timely starts, three late and 53 false versus 33 timely, two late and 58 false for instantaneous motion. Median lead on timely hits was 61 ticks (0.95 seconds) with history. The exact cutoff uses later scores and belongs in retrospective review only.

**Gunshot review.** For spectator review, describe the visible turn and its timing. Even on matched off-axis shots, only about 18% showed a 20° correction toward the original bearing within half a second. A shot alone is a poor trigger for a reaction highlight. Avoid claiming the player heard it, should have turned, or knew the shooter's position. Keep hidden bearings out of player advice.

**Pause at the first defuse.** At a 50% threshold, the spectator model with attacker motion flagged 47 of 103 attempts for release before one second. It caught 37 of 51 early stops with 10 false alarms, versus 39 hits and 17 false alarms without movement. Mean flagged probability was 71% against 79% observed. Median warning on hits was nine ticks (0.14 seconds), with only seven giving a quarter second. Use a freeze frame. Ask whether the CT stays on the bomb, then reveal what happens next. CT won ten of those 37 correctly flagged rounds. Avoid calling an early stop a mistake or implying the defuser knew enemy positions.

**Before the tap.** For spectator review pause when the CT comes within 100 units. At a 50% cutoff the attacker movement model flagged 25 of 150 approaches. It caught 14 of 43 short attempts, 13 with at least a quarter second until release. Median lead to release was 0.37 seconds. Six flags had no start within a second and five held for at least a second. Mean forecast on flags was 61% against 56% observed. Use this to select clips for review. Avoid calling a fake or inferring intent from a release.

**Warning time matters.** At a 50% threshold, waiting eight ticks before calling a short attempt reduced false alarms from 11 to nine, but only seven calls had a quarter second to spare versus 13 at entry. Calling on either forecast gave 13 timely hits and 12 false alarms. Keep the entry forecast for advance warnings. The later forecast better estimates probability during a replay pause.

**Equal review budget.** At first proximity, ranking 25 clips by the chance of a short attempt yielded 13 with a quarter second of lead, one late and 11 misses. Training explicitly for that lead yielded 11 timely, one late and 13 misses. Keep the simpler ranking for offline review. The top 25 cutoff requires the full replay set.

**After a short release.** Follow the original defuser in spectator review. Among 34 attempts followed by another activation, that player was first back 32 times. Median gap to the next attempt was 3.08 seconds. Seventeen other rounds had no further activation. Avoid assuming a teammate will take over or that the first tap was a deliberate fake.

**Reviewing support.** Once a replay shows the first hit, pause and compare teammates' earlier sight lines and aim toward the shooter. With multiple potential helpers these angles improved the forecast of who returned damage. The review uses spectator information and a known matchup. Avoid inferring that a teammate saw the shooter or could safely trade.

**Review a trade after it happens.** Freeze the replay before the opening kill. Compare where each surviving teammate was aiming with who was closest to the opener. Aim ranked the eventual trader first in 97 of 133 trades, proximity in 89. That gap remains uncertain. Avoid live trade calls. At a 30% threshold, 66 of 96 alerts were false and 103 of 133 trades were missed. These spectator estimates cannot tell whether a player noticed an opponent.

**Opening replay timing.** Pause at the first kill and review the surviving teammates' angles against the opener. The opening-tick aim model ranked the trader first in 111 of 133 actual trades. At a 50% trade threshold it flagged 67 of 1,041 openings, with 41 trades, 36 correct names and 26 false alarms. Only four of those 41 trades left a full second of warning. Use this for spectator replay review. A player cannot assume a clear line or knowledge of the shooter from these estimates.

**Lead time limits.** In a retrospective ranking of 1,041 openings, the 50 strongest Allocate trade calls with at least half a second of warning included 14 of 80 qualifying trades, 13 correct trader names and 36 misses. With a full second required, only five of 50 calls succeeded against 9.2 expected. Use the scores to shortlist replay clips for a human reviewer. Avoid giving a live warning based on this ranking.

**Reviewing a second angle.** At the opening kill, pause and trace which sight lines a short strafe could open for each side. Then watch whether a different teammate takes the next fight. This replay exercise uses spectator geometry. A projected line alone cannot tell us that a player saw the opponent, chose to swing or had a safe route.

**Checking a possible crossfire.** In spectator review, move through one target's path and check whether both teammates could cover the same position at the same instant. Two lines that require opposite strafes do not demonstrate simultaneous coverage. Only 11 of the 50 highest-ranked targets took gun damage from two or more players within two seconds, versus 24 predicted. Keep this as a review question.

**Interpreting the shortlist.** With recalibration, the highest 50 spectator forecasts expected 11.6 targets to take damage from multiple players and 10 did. The original ranking expected 24.3 and produced 11. The revised estimate is more realistic for this group but still leaves 40 false alarms. Treat these clips as candidates for review.

**Calling a busy fight.** A replay reviewer can flag that several players are exposed at once. Avoid naming the likely winning side on that evidence alone. The model improved predictions of total deaths within two seconds without improving which team lost more players.

**After a reply kill.** Count new kills on both sides until two seconds after the opening. In 385 cases with a unique next gun kill, that killer's side led the additional gun exchanges in 327, tied in 52 and fell behind in six. These counts exclude the opening and say nothing on their own about who won the round.

**Reviewing a rotation.** Freeze the replay at the opening kill. Compare the carrier's route to each site and how quickly surviving teammates and defenders could get there. Check the eventual plant separately. In the 518 rounds that reached a plant, the route model favored the eventual site 418 times. This is spectator analysis and cannot establish what the carrier knew.

**Fast plant review.** The top 50 spectator clips ranked by Route included 27 plants within 15 seconds, against 29 expected. Of these, 22 had at least five seconds of lead. The shortlist missed 97 of 124 plants and included 23 false alarms. Review the carrier's path and defender access before suggesting that an opening kill enabled the plant.

**Reviewing a threatened carrier.** In 846 openings with a C4 holder, the shared survival model's highest 50 forecasts included 33 of the 111 holders who died within five seconds before a plant. It predicted 32.2 and missed 78 elsewhere. Review the actual handoff before describing a bomb drop. These rankings use spectator information.

**Holder changes.** Check the replay between inventory snapshots before calling a handoff. Of 25 different holders observed roughly two to five seconds after the opening, 16 original holders were still alive and nine were dead by the check. Another 73 clips showed no live holder at the check. Neither pattern alone establishes a deliberate pass.

**Checking recoveries.** In the 20 highest-ranked unheld cases with a previous holder location, nine had a new holder at the next check versus 11 expected. Review whether C4 moved after the recorded drop before discussing who could recover it. A pickup by another player does not establish that a pass was intended.

**Reviewing a potential trade.** At the original kill, pause the spectator replay and check which teammate could cover the angle. Replay the next two seconds to see whether another death interrupted that opportunity. With roughly one false alarm in three and less than half a second of median warning on successful flags, use this for retrospective review. Never turn a spectator estimate into a call about an unseen opponent or an accusation that a teammate missed a trade.

**Reviewing smoke.** Check the player camera at the turn and again at contact. A replay ray can cross an estimated smoke volume before the angle opens. Describe the crosshair movement and timing. Avoid claiming the player saw an opponent through smoke.

**Reviewing the bomb carrier.** Pause at the reference fight and identify who held C4. Check inventory again at contact. If the player died after passing or dropping C4, describe the transfer separately. A short spectator warning is useful for locating a replay moment and cannot establish that the team should have moved the bomb.

**Checking recovery time.** First check the plant and round-end ticks. If play continued after a death drop, show the nearest surviving teammate and the time until the next recorded pickup. A round ending before a teammate reaches C4 gives little evidence about the decision to recover it.

**A single spectator call.** At the first qualifying site forecast, describe the likely destination and leave room for the round to end before a plant. For example, “The attack is leaning toward B. The next fight may decide whether they get the bomb down.” In player review, use only evidence available from that player's view or recorded team communication. Do not reveal a forecast derived from hidden positions.
