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
