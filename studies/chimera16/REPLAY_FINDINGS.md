# Chimera 16 replay findings · December 18

**Keep the current round model.** The demos support useful predictions about who will act next. Many changes that improved those predictions barely moved the round forecast.

## Round winner

Lower Brier is better. The 12,396 scored development windows come from 16 series. The team split excludes the evaluated teams from fitting. The map split also excludes the evaluated map. Validation and independent confirmation stayed closed.

| Development forecast | Teams | Maps |
| --- | ---: | ---: |
| [Retained benchmark](development/flightscore.csv) | 0.150678 | 0.152406 |
| [Exploratory territory and player features](development/territorymix.csv) | 0.149806 | 0.151530 |
| [Opening equipment with fixed offsets](development/freezemix.csv) | 0.148449 | 0.150816 |

The last row uses choices informed by earlier development results. Both series intervals for adding opening equipment to the fixed offsets include zero. Repeated development comparisons also favor selecting a result that looks good by chance. [Reassigning territory contributions](development/territorymix.csv) among teammates retained much of the apparent improvement. None of these comparisons establishes how much an individual player caused the outcome to change.

## What the replay can explain

- **Which teammate responds.** [When one teammate had a potential sightline sampled within eight ticks](development/helprank.csv), that player damaged the attacker in all 30 cases where a helper replied. In 54 other cases nobody replied. The 30 replies include 12 scored and 18 extra development cases. Both fitted models identified 11 of those 12 scored responders. Across all 96 scored replies, adding sight to geometry and prior engagement cost one correct pick on each split.
- **Which gunshots continue a burst.** [Three preceding shots](development/burstpath.csv) predicted the next discharge within one tick in 183 of 202 scored cases and 256 of 280 extra cases. Some apparent instant reactions are consistent with continuing fire.
- **Which way players turn.** [With competing directions on opposite sides](development/cuechoice.csv), 29% turned more than 13.5 degrees in half a second toward the hidden step and 8% toward the teammate firing. Extra development gave 26% and 13%. Prior turns favored the gunner. [Controlling for repeated listeners and influential series](development/laneturn.csv) erased most of the round prediction gain from turning toward a point projected ahead of the gunner.
- **Who is at risk from a grenade.** [Bounce, blast sightlines and short movement projections](development/flightscore.csv) reduced map-transfer Brier for the first HE damage pair from 0.044208 to 0.026263. Round Brier worsened slightly, from 0.152406 to 0.152427. The two scores measure different outcomes.
- **How many threats are visible.** [Counting additional opponents once per observer and frame](development/focusfate.csv) after controlling for historical damage improved overall Brier by 0.000017 on teams and 0.000013 on maps. These are small exploratory changes to the clock forecast. They cannot be added to the gains above.

## Calibration check

[Expected calibration error](development/focuscal.csv) fell from 0.016466 to 0.016265 on teams and from 0.017048 to 0.016985 on maps when the extra-target adjustment controlled for health changes across all visible opponents. These comparisons use the exploratory clock forecast. Historical sightlines alone retained most of the Brier gain. The cutoff snapshot alone slightly worsened Brier on both splits. Team calibration worsened under two simpler control sets. These changes are too small and inconsistent to justify replacing the benchmark.

## Limits of the evidence

The analysis follows all ten replay slots. A step-marked player_sound message supplies a source and radius. Weapon discharges indicate possible sound cues. Neither tells us who heard them. Potential sight uses map geometry, field of view, smoke and estimated flash effects at sampled times. Communication and attention remain unknown. Some analyses require survival through a response window. Several players and frames can describe the same fight. The [research log](README.md) records the individual controls, timing rules and negative results.
