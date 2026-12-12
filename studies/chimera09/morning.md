# Chimera 09 · Overnight research report
December 12, 2026 · Local CPU · No paid compute

Training began at 1:41 a.m. Pacific. The final timing study finished at 7:20 a.m. I then verified and packaged the experimental mixture on the development cohorts.

**Use the four-second motion model for offline replay research.** It beat an equally sized distance-only model in 19 of 23 additional professional series. The most promising follow-up is a simple average of its probabilities and those from a regularized linear model. That combination still needs an independent test.

## What the model predicts

For a team with at least two active players, the model estimates the probability that mean horizontal distance between those teammates will grow by more than 100 game units over the next five seconds. It sees nine spectator snapshots over four seconds, sampled at 2 Hz. Forecasts start four seconds after freeze end and repeat every two seconds through second 30. The forecast roster stays fixed, with last observed living positions carried through departures or round end.

The model encodes each active pair with the same small neural network. It combines the average and maximum pair representations with side, active count and elapsed time. Mirage, Dust2, Inferno and Ancient have their own output layers. Other maps use the shared output. The additional movement features capture how quickly the two players move, how their speeds differ, how fast they move relative to each other and how fast the pair midpoint moves.

## Primary evidence from the frozen comparison

The 23 additional series provided 14,086 overlapping windows on seven maps. They had been used in a separate post-plant study and were new to this expansion experiment. The selection and scoring rule were written before scoring the frozen networks. Each series receives equal weight. Lower Brier means more accurate probabilities.

| Evaluation | Distances only | With motion | Series improved |
|---|---:|---:|---:|
| All windows | .161483 | **.159875** | 19/23 |
| Four familiar maps | .159392 | .157845 | 13/15 |
| Anubis, Nuke and Overpass | .165403 | .163680 | 6/8 |
| Seconds 12–30 | .172742 | .171087 | 19/23 |
| Only seconds 4, 14 and 24 | .134251 | .133661 | 16/23 |

The primary gain was **.001608 Brier, about 1.0%**. The 95% paired series bootstrap interval was .001066 to .002147 from 20,000 resamples. The sparse comparison was less certain, with an interval of −.000239 to .001384. Teams recur and tournament independence is unknown. The intervals condition on these trained models and do not account for repeated use of the development data.

The research comparison averages the scores of five independent groups of three training seeds. The portable predictor averages all 15 model probabilities first. This produced .159397 versus .161122 for an equally large distance ensemble on the same series. Both calculations use the same evidence.

## What transferred

Development used 52 demos from 48 series across ten event groups, with Budapest and StarSeries as additional checks. All development numbers below come from holding out whole events, then averaging series within each event and events equally. The two rightmost columns measure different degrees of transfer.

| Model | Event held out | Both map and event held out |
|---|---:|---:|
| Shared distance model | .149337 | .152872 |
| Map-specific distance model | .147548 | .152936 |
| Motion model | .147092 | .153235 |
| Linear model with map interactions and .01 penalty | .147094 | .154483 |
| Equal mixture of motion and linear probabilities | **.146115** | **.152484** |

**Map-specific outputs help most on familiar maps.** At 960 updates they beat the shared distance model in nine of ten event groups. The advantage disappeared when the test map was also removed from training. On the 23-series check, specialization helped most in the opening seconds. Across 40 within-event shuffles of map identifiers, none matched the original first seed group's score.

**Recent movement accounts for most of the predictive gain.** The event-held-out score improved from .166446 with a current snapshot to .148211 with one second of history and .147092 with four seconds. With both event and map held out, four seconds beat one second by only .000276. Explicit pair-connectivity modeling, random movement-feature masking and post-hoc calibration did not yield reliable overall improvements.

**A linear model remains competitive.** Each outer fold selected the same map-interaction model and regularization strength using only other events. The equal mixture beat the neural predictor in nine of ten held-out events and both components in seven. It scored .160083 on Budapest and .157357 on StarSeries. Under sparse sampling it slightly trailed the neural predictor. These are exploratory results. The mixture has not been evaluated on the 23-series replication sample.

**Time encoding helped mainly during openings.** Supplying separate indicators for each two-second mark and side improved ordinary event Brier from .147039 to .146616 against an equally sized control. The gain reversed under sparse sampling (.112997 to .113271). This remains a development result.

## Verification and limits

- All 30 primary neural checkpoints were refitted from the training cache in a separate loop. Every parameter matched exactly. The standalone NumPy implementation reproduced 70,430 three-seed group predictions within .00000021.
- A second label implementation reproduced all 14,086 expansion and contraction labels. Using 64 Hz instead of 2 Hz for last-live carry changed ten expansion labels and retained a .001592 Brier gain.
- No cross-cohort early movement signatures matched at either tested precision across 80 series. This check may miss differently sampled or partial copies.
- Omitting each team in turn from scoring left the gain positive. These checks do not demonstrate transfer to unseen teams. The model forecasts observed spectator behavior and cannot establish whether spreading out was strategically correct.

## Next experiment

I froze the equal mixture and the current motion model for a prospective test. Both replayed 13,626 development windows within .00000014 of the saved component predictions. The research archive includes the candidate, its checksums and a test protocol in outputs/chimera09/challenger. The next step is to collect another tournament sample. Keep full tournament and series boundaries, report familiar and new maps separately, and retain a sparse-window check. Reserve the 23 series used here for historical comparison. Use an untouched cohort for the next promotion decision.

The standalone predictor includes an example and requires only NumPy. The replication package includes the fitted weights and cached data for the main comparison. The research archive contains the study scripts, result tables, chronological notes and reproduction guide.
